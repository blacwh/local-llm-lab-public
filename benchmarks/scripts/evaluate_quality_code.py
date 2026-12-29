"""Run one operator-reviewed Task 2 candidate in an existing rootless Docker sandbox."""

import argparse
import hashlib
import json
import os
import re
import selectors
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

if __package__:
    from .quality_evaluation import CASES
else:
    from quality_evaluation import CASES


# Only the isolated interpreter runs this harness. Expected values stay outside it.
HARNESS = """
import contextlib
import io
import json
import sys

payload = json.load(sys.stdin)
intervals = payload["input"]
original = [row[:] for row in intervals]
namespace = {}
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    exec(compile(payload["source"], "candidate", "exec"), namespace)
    result = namespace["merge_intervals"](intervals)
valid = type(result) is list and all(
    type(row) is list and len(row) == 2 and all(type(value) is int for value in row)
    for row in result
)
print(json.dumps({
    "valid_shape": valid, "actual": result if valid else None,
    "input_unchanged": intervals == original,
}))
"""


class SandboxUnavailable(RuntimeError):
    """The configured isolation could not be used."""


def inspect_json(docker, *args):
    completed = subprocess.run(
        [*docker, *args], check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5,
    )
    return json.loads(completed.stdout)


def approved_runtime(image):
    executable = shutil.which("docker")
    socket = Path(f"/run/user/{os.getuid()}/docker.sock")
    if not executable or os.getuid() == 0 or not socket.is_socket():
        raise ValueError("An existing local rootless Docker socket is required")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
        raise ValueError("Use a reviewed, already-local Python image ID")
    docker = [executable, "--host", f"unix://{socket}"]
    info = inspect_json(docker, "info", "--format", "{{json .}}")
    security = info.get("SecurityOptions") or []
    warnings = info.get("Warnings") or []
    if (
        "name=rootless" not in security or "name=seccomp,profile=builtin" not in security
        or info.get("CgroupVersion") != "2" or info.get("CgroupDriver") != "systemd"
        or any(re.search(r"no (?:memory|swap|cpu|pids)|not support", warning, re.I) for warning in warnings)
    ):
        raise ValueError("Rootless Docker with built-in seccomp and systemd cgroup v2 is required")
    metadata = inspect_json(docker, "image", "inspect", image)
    if len(metadata) != 1 or metadata[0]["Id"] != image or metadata[0]["Config"].get("Volumes"):
        raise ValueError("The approved image must be local and declare no volumes")
    return docker


def run_bounded(command, payload):
    deadline = time.monotonic() + 10
    output = bytearray()
    with tempfile.TemporaryFile() as input_file:
        input_file.write(payload)
        input_file.seek(0)
        with subprocess.Popen(command, stdin=input_file, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as process:
            try:
                with selectors.DefaultSelector() as selector:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    while True:
                        if not selector.select(max(0, deadline - time.monotonic())):
                            raise TimeoutError("Sandbox exceeded its time budget")
                        chunk = os.read(process.stdout.fileno(), 4096)
                        if not chunk:
                            break
                        output.extend(chunk)
                        if len(output) > 32768:
                            raise ValueError("Sandbox exceeded its output budget")
                code = process.wait(timeout=max(0, deadline - time.monotonic()))
                if code in (125, 126, 127):
                    raise SandboxUnavailable("The isolated interpreter could not be started")
                if code != 0:
                    raise ValueError("Isolated interpreter failed")
            finally:
                if process.poll() is None:
                    process.kill()
    return json.loads(output)


def isolated_case(docker, image, source, case):
    name = f"llm-quality-{uuid.uuid4().hex}"
    command = [
        *docker, "run", "--name", name, "--interactive", "--pull=never",
        "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--user=65534:65534", "--ipc=none", "--pids-limit=16", "--memory=128m",
        "--memory-swap=128m", "--cpus=0.5", "--runtime=runc", "--log-driver=none",
        "--entrypoint=/usr/bin/env", image, "-i", "PATH=/usr/local/bin:/usr/bin:/bin",
        "python3", "-I", "-c", HARNESS,
    ]
    try:
        result = run_bounded(command, json.dumps({"source": source, "input": case["input"]}).encode())
        if not isinstance(result, dict) or set(result) != {"valid_shape", "actual", "input_unchanged"}:
            raise ValueError("Invalid sandbox result")
        actual = result["actual"]
        valid = isinstance(actual, list) and all(
            isinstance(row, list) and len(row) == 2 and all(type(value) is int for value in row)
            for row in actual
        )
        correct = result["valid_shape"] is True and valid and actual == case["expected"]
        immutable = result["input_unchanged"] is True
        return {"id": case["id"], "passed": correct and immutable, "actual": result["actual"],
                "expected": case["expected"], "input_unchanged": immutable, "error": None}
    except (ValueError, TimeoutError, OSError, subprocess.TimeoutExpired) as exc:
        return {"id": case["id"], "passed": False, "actual": None, "expected": case["expected"],
                "input_unchanged": None, "error": str(exc) if isinstance(exc, ValueError) else type(exc).__name__}
    finally:
        try:
            cleanup = subprocess.run([*docker, "rm", "-f", name], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            raise SandboxUnavailable(f"Could not verify sandbox cleanup for {name}") from None
        if cleanup.returncode and b"No such container" not in cleanup.stderr:
            raise SandboxUnavailable(f"Could not verify sandbox cleanup for {name}")


def evaluate(run_dir, candidate, approved_sha256, image, *, approved):
    if not approved:
        raise ValueError("Review the exact candidate before giving execution approval")
    if not re.fullmatch(r"model-[123]-prompt-2-untrusted-code\.txt", candidate):
        raise ValueError("Select a generated Task 2 candidate basename")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("experiment") != "chapter03-quality-evaluation":
        raise ValueError("Select a Chapter 03.4 run directory")
    candidates = json.loads((run_dir / "task-2-candidates.json").read_text(encoding="utf-8"))
    entry = next((row for row in candidates if row["candidate"] == candidate), None)
    if entry is None or entry["status"] != "pending_approval":
        raise ValueError("A completed Task 2 candidate is required")
    source = (run_dir / candidate).read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != entry["sha256"] or digest != approved_sha256:
        raise ValueError("Candidate bytes differ from the generated or operator-reviewed candidate")
    if json.loads((run_dir / "task-2-tests.json").read_text(encoding="utf-8")) != CASES:
        raise ValueError("Saved tests differ from the fixed seven cases")
    docker = approved_runtime(image)
    outcomes = [isolated_case(docker, image, source.decode("utf-8"), case) for case in CASES]
    path = run_dir / f"{candidate.removesuffix('-untrusted-code.txt')}-evaluation-{uuid.uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump({
            "candidate": candidate, "candidate_sha256": digest, "model": entry["model"],
            "request_id": entry["request_id"], "image_id": image, "outcomes": outcomes,
            "passed": sum(row["passed"] is True for row in outcomes), "total": len(CASES),
        }, stream, indent=2)
        stream.write("\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--approved-sha256", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--approve-isolated-execution", action="store_true")
    args = parser.parse_args()
    try:
        result = evaluate(args.run_dir, args.candidate, args.approved_sha256, args.image_id,
                          approved=args.approve_isolated_execution)
    except (OSError, ValueError, SandboxUnavailable, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Evaluation stopped: {exc}\n")
    print(result)


if __name__ == "__main__":
    main()
