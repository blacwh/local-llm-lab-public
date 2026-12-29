"""Quality artifact and sandbox orchestration tests. No inference or generated-code execution."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.scripts import evaluate_quality_code as evaluator
from benchmarks.scripts import quality_evaluation as quality


CONFIG = Path(__file__).resolve().parents[1] / "benchmarks/configs/quality-evaluation.json"


class QualityTests(unittest.TestCase):
    def test_json_parse_schema_and_values_are_separate(self):
        expected = quality.REFERENCE
        cases = [
            (json.dumps(expected), (True, True, True)),
            ("```json\n" + json.dumps(expected) + "\n```", (False, None, None)),
            (json.dumps({**expected, "extra": 1}), (True, False, True)),
            (json.dumps({**expected, "http_status": True}), (True, False, False)),
            (json.dumps({**expected, "status": "closed"}), (True, True, False)),
            ('{"ticket_id":"other",' + json.dumps(expected)[1:], (True, False, False)),
        ]
        for answer, outcome in cases:
            with self.subTest(answer=answer):
                result = quality.validate_json_answer(answer)
                self.assertEqual(tuple(result[key] for key in ("parse_success", "schema_valid", "values_correct")),
                                 outcome)
        self.assertFalse(quality.validate_json_answer('{"http_status":NaN}')["parse_success"])

    def test_collection_saves_nine_task_rows_with_no_code_execution(self):
        def compare(run_dir, index, model, config, *, warmup_token_cap):
            self.assertEqual(warmup_token_cap, 64)
            self.assertEqual(config["request"]["options"]["num_predict"], 2048)
            self.assertNotIn("format", config["request"])
            answers = ["explanation", "```python\ndef merge_intervals(x): return x\n```", json.dumps(quality.REFERENCE)]
            if index == 3:
                answers[2] = ""
            for prompt_id, answer in enumerate(answers, 1):
                model["requests"].append({
                    "id": f"model-{index}-prompt-{prompt_id}", "phase": "measurement", "prompt_id": prompt_id,
                    "status": "completed", "client": {"response_text": answer, "thinking_text": "reasoning"},
                    "server": {"eval_count": 2048 if not answer else 20, "done_reason": "length" if not answer else "stop"},
                })
            model["status"] = "completed"

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with patch.object(quality.comparison, "compare_model", side_effect=compare) as mocked:
                report = quality.run_quality(path, CONFIG, allow_model_unload=True)
            self.assertEqual(mocked.call_count, 3)
            self.assertEqual(report["status"], "completed")
            self.assertEqual(len(list(path.glob("*-visible.txt"))), 9)
            self.assertEqual(len(list(path.glob("*-untrusted-code.txt"))), 3)
            candidates = json.loads((path / "task-2-candidates.json").read_text())
            self.assertEqual(candidates[0]["extraction"], "single_markdown_fence")
            self.assertEqual(candidates[0]["status"], "pending_approval")
            self.assertEqual(len(json.loads((path / "task-2-tests.json").read_text())), 7)
            self.assertIn("Output budget exhausted", (path / "summary.txt").read_text())
            checks = json.loads((path / "task-3-validation.json").read_text())
            self.assertTrue(checks[0]["values_correct"])
            self.assertFalse(checks[-1]["parse_success"])

    def test_no_inference_without_unload_authorization(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(quality.comparison, "compare_model") as compare:
            report = quality.run_quality(Path(directory), CONFIG)
        compare.assert_not_called()
        self.assertEqual(report["status"], "failed")


class IsolatedEvaluationTests(unittest.TestCase):
    def test_review_and_runtime_preflight_precede_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            candidate = "model-1-prompt-2-untrusted-code.txt"
            source = b"synthetic text"
            digest = hashlib.sha256(source).hexdigest()
            (path / candidate).write_bytes(source)
            quality.bench.write_json(path / "config.json", {"experiment": "chapter03-quality-evaluation"})
            quality.bench.write_json(path / "task-2-tests.json", quality.CASES)
            quality.bench.write_json(path / "task-2-candidates.json", [{
                "candidate": candidate, "sha256": digest, "status": "pending_approval",
                "request_id": "model-1-prompt-2", "model": "synthetic",
            }])
            with (
                patch.object(evaluator, "approved_runtime", side_effect=ValueError("sandbox unavailable")) as runtime,
                patch.object(evaluator, "isolated_case") as isolated,
            ):
                with self.assertRaisesRegex(ValueError, "approval"):
                    evaluator.evaluate(path, candidate, digest, "image", approved=False)
                with self.assertRaisesRegex(ValueError, "bytes differ"):
                    evaluator.evaluate(path, candidate, "wrong", "image", approved=True)
                runtime.assert_not_called()
                with self.assertRaisesRegex(ValueError, "sandbox unavailable"):
                    evaluator.evaluate(path, candidate, digest, "image", approved=True)
                isolated.assert_not_called()
                self.assertEqual(list(path.glob("*-evaluation-*.json")), [])
            with (
                patch.object(evaluator, "approved_runtime", return_value=["docker"]),
                patch.object(evaluator, "isolated_case",
                             side_effect=lambda runtime, image, source, case: {"id": case["id"], "passed": True}),
            ):
                result = evaluator.evaluate(path, candidate, digest, "image", approved=True)
                self.assertEqual(json.loads(result.read_text())["passed"], 7)

    def test_container_command_and_mutation_check(self):
        case = quality.CASES[-1]
        with (
            patch.object(evaluator, "run_bounded", return_value={
                "valid_shape": True, "actual": case["expected"], "input_unchanged": False,
            }) as sandbox,
            patch.object(evaluator.subprocess, "run") as cleanup,
        ):
            cleanup.return_value.returncode = 0
            outcome = evaluator.isolated_case(["docker"], "fixture-image", "untrusted", case)
        self.assertFalse(outcome["passed"])
        command, payload = sandbox.call_args.args
        self.assertIn("--network=none", command)
        self.assertIn("--read-only", command)
        self.assertIn("--pull=never", command)
        self.assertIn("--cap-drop=ALL", command)
        self.assertNotIn("-v", command)
        self.assertNotIn("expected", json.loads(payload))
        self.assertEqual(cleanup.call_args.args[0][1:3], ["rm", "-f"])
