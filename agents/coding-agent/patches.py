"""Private pricing proposals. Only the operator command can replace a file."""

import argparse
import ast
import difflib
import fcntl
import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from uuid import uuid4

from pydantic import Field, ValidationError

import workspace as ws
from registry import Arguments, Tool, encode, registry
from workspace import Rejected

HOME = ".ch06-3-pricing"
TARGET = "pricing.py"
LIMIT = ws.Limits().file_bytes
ID = r"^[a-f0-9]{24}$"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Replacement(Arguments):
    path: str = Field(min_length=1, max_length=128)
    old_text: str = Field(min_length=1, max_length=512)
    new_text: str = Field(min_length=1, max_length=512)


class Reference(Arguments):
    proposal_id: str = Field(pattern=ID, min_length=24, max_length=24)


def initialize():
    with ws.fixture() as original:
        files = {name: ws.read_bytes(original, name, LIMIT) for name in ws.FILES}
    if any(data != ws.FILES[name].encode() for name, data in files.items()):
        raise Rejected("original_changed")
    with ws.directory(ws.ROOT / "scratch") as scratch:
        os.mkdir(HOME, 0o700, dir_fd=scratch)
        with ws.directory(HOME, scratch) as home:
            os.mkdir("work", 0o700, dir_fd=home)
            with ws.directory("work", home) as root:
                for name, data in files.items():
                    ws.create_file(root, name, data)
                    if name != TARGET:
                        os.chmod(name, 0o400, dir_fd=root, follow_symlinks=False)
            ws.create_file(home, "original.json", encode({k: sha(v) for k, v in files.items()}))
            ws.create_file(home, ".workspace", uuid4().hex.encode())


@contextmanager
def private(*, expected_root=None, lock=True):
    with ws.directory(ws.ROOT / "scratch") as scratch, ws.directory(HOME, scratch) as home:
        with ws.directory("work", home) as root:
            for fd in (root, home):
                info = os.fstat(fd)
                if info.st_uid != os.getuid() or info.st_mode & 0o077:
                    raise Rejected("unsafe_workspace")
            if expected_root is not None and not os.path.samestat(os.fstat(expected_root), os.fstat(root)):
                raise Rejected("workspace_changed")
            if lock:
                fcntl.flock(home, fcntl.LOCK_EX | fcntl.LOCK_NB)
            marker = ws.read_bytes(home, ".workspace", 32)
            if not re.fullmatch(b"[a-f0-9]{32}", marker):
                raise Rejected("invalid_workspace")
            yield home, root, marker.decode()


@contextmanager
def working_copy():
    with private(lock=False) as (_, root, _):
        yield root


def source(root):
    data = ws.read_bytes(root, TARGET, LIMIT)
    if any(not 32 <= c <= 126 and c not in (9, 10) for c in data):
        raise Rejected("unsafe_text")
    return data.decode("ascii")


def difference(before, after):
    lines = difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                 fromfile="a/pricing.py", tofile="b/pricing.py")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in lines)


def build(marker, before, args):
    if args.path != TARGET:
        raise Rejected("path_denied")
    old, new = args.old_text, args.new_text
    if not old.strip() or not new.strip() or old == new:
        raise Rejected("invalid_replacement")
    if any(not 32 <= ord(c) <= 126 and c not in "\t\n" for c in old + new):
        raise Rejected("unsafe_text")
    first = before.find(old)
    if first < 0 or before.find(old, first + 1) >= 0:
        raise Rejected("match_not_unique")
    after = before.replace(old, new, 1)
    if len(after) > LIMIT:
        raise Rejected("file_too_large")
    payload = {"workspace": marker, "base_sha256": sha(before.encode()), **args.model_dump(),
               "after_sha256": sha(after.encode()), "diff": difference(before, after)}
    digest = sha(encode(payload))
    return {**payload, "proposal_id": digest[:24], "approval_digest": digest}, after


def propose(root, args, limit):
    with private(expected_root=root) as (home, _, marker):
        record, _ = build(marker, source(root), args)
        name = record["proposal_id"] + ".json"
        try:
            ws.create_file(home, name, encode(record))
        except FileExistsError:
            if ws.read_bytes(home, name, 8 * LIMIT) != encode(record):
                raise Rejected("proposal_changed")
        return [{"proposal_id": record["proposal_id"]}]


def load(home, root, marker, proposal_id):
    Reference(proposal_id=proposal_id)
    try:
        raw = ws.read_bytes(home, proposal_id + ".json", 8 * LIMIT)
    except FileNotFoundError:
        raise Rejected("unknown_proposal") from None
    before = source(root)
    try:
        stored = json.loads(raw)
        args = Replacement(**{k: stored[k] for k in Replacement.model_fields})
        if stored["base_sha256"] != sha(before.encode()):
            raise Rejected("stale_source")
        record, after = build(marker, before, args)
    except (KeyError, TypeError, ValueError, RecursionError):
        raise Rejected("invalid_proposal") from None
    if record["proposal_id"] != proposal_id or encode(record) != raw:
        raise Rejected("proposal_changed")
    try:
        ast.parse(after, filename=TARGET)
        valid = True
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        valid = False
    record["validation"] = {"applicable": True, "syntax_valid": valid, "functional": "unverified"}
    return record, before, after


def validate(root, args, limit):
    with private(expected_root=root) as (home, _, marker):
        record, _, _ = load(home, root, marker, args.proposal_id)
        return [record["validation"]]


def patch_registry():
    tools = registry(workspace=working_copy, permissions=("read", "proposal"))
    tools.register(Tool("propose_patch", "Exact unique edit to pricing.py. Returns proposal_id.",
                        Replacement, propose, "proposal"))
    tools.register(Tool("validate_patch", "Check applicability and syntax.", Reference, validate, "proposal"))
    return tools


def review(proposal_id):
    with private() as state:
        return load(*state, proposal_id)[0]


def apply(proposal_id, approval):
    """Reopen after operator review. Record intent before atomic replacement."""
    Reference(proposal_id=proposal_id)
    with private() as (home, root, marker):
        attempt = uuid4().hex
        audit = {"proposal_id": proposal_id, "approval": "missing", "status": "rejected",
                 "before_sha256": None, "after_sha256": None, "applied_diff": ""}
        try:
            record, before, after = load(home, root, marker, proposal_id)
            digest = record["approval_digest"]
            audit.update(approval_digest=digest, before_sha256=record["base_sha256"],
                         validation=record["validation"], path=TARGET)
            if approval != "APPROVE " + digest:
                audit["approval"] = "declined" if approval == "DECLINE" else "missing_or_mismatched"
                raise Rejected("approval_required")
            audit["approval"] = "approved"
            if not record["validation"]["syntax_valid"]:
                raise Rejected("invalid_syntax")
            ws.create_file(home, attempt + ".intent.json", encode({**audit, "status": "authorized"}))
            temporary = attempt + ".tmp"
            ws.create_file(home, temporary, after.encode())
            try:
                checked, _, _ = load(home, root, marker, proposal_id)
                if checked != record or ws.read_bytes(home, temporary, LIMIT) != after.encode():
                    raise Rejected("proposal_changed")
                os.replace(temporary, TARGET, src_dir_fd=home, dst_dir_fd=root)
            finally:
                try:
                    os.unlink(temporary, dir_fd=home)
                except FileNotFoundError:
                    pass
            audit.update(status="unconfirmed", after_sha256=None)
            actual = source(root)
            audit.update(after_sha256=sha(actual.encode()), applied_diff=difference(before, actual))
            if actual != after:
                raise Rejected("post_write_mismatch")
            audit["status"] = "applied"
        except Rejected as exc:
            audit["error"] = str(exc)
        except OSError:
            audit["error"] = "filesystem_error"
        if audit["status"] == "rejected":
            try:
                unchanged = sha(source(root).encode())
                if audit["before_sha256"] is None:
                    audit["before_sha256"] = unchanged
                audit["after_sha256"] = unchanged
            except (Rejected, OSError):
                pass
        try:
            ws.create_file(home, attempt + ".application.json", encode(audit))
        except OSError:
            print("Audit write failed. Inspect the target before any further action.", file=sys.stderr)
            raise
        return audit


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    for command in ("review", "apply"):
        commands.add_parser(command).add_argument("proposal_id")
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            initialize()
            print("Initialized scratch/.ch06-3-pricing/work")
            return 0
        record = review(args.proposal_id)
        print(record["diff"], end="")
        print(json.dumps({k: record[k] for k in ("path", "proposal_id", "approval_digest",
                                                 "validation")}, indent=2))
        if args.command == "review":
            return 0
        approval = ""
        if sys.stdin.isatty() and sys.stdout.isatty() and record["validation"]["syntax_valid"]:
            try:
                approval = input("Type APPROVE followed by a space and the full digest, or DECLINE: ")
            except (KeyboardInterrupt, EOFError):
                pass
        audit = apply(args.proposal_id, approval)
        print(json.dumps(audit, indent=2))
        return int(audit["status"] != "applied")
    except FileExistsError:
        print("Workspace already exists")
    except Rejected as exc:
        print(str(exc))
    except (OSError, ValidationError):
        print("Invalid proposal identifier or unavailable private workspace")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
