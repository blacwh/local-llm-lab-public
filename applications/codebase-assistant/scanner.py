"""Read tracked working-tree text and export optional citation metadata on Linux."""

import argparse
import io
import json
import os
import re
import stat
import subprocess
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Iterator

FILE_LIMIT = 512 * 1024
TOTAL_LIMIT = 16 * 1024 * 1024
EXTENSIONS = {
    ".py": "Python", ".pyi": "Python", ".js": "JavaScript", ".jsx": "JavaScript",
    ".mjs": "JavaScript", ".cjs": "JavaScript", ".ts": "TypeScript",
    ".tsx": "TypeScript", ".md": "Markdown", ".markdown": "Markdown",
    ".json": "JSON", ".yaml": "YAML", ".yml": "YAML", ".toml": "TOML",
    ".sh": "Shell", ".bash": "Shell", ".ini": "Config", ".cfg": "Config",
    ".conf": "Config",
}
FILENAMES = {
    ".gitignore", ".gitattributes", ".editorconfig", ".dockerignore",
    "dockerfile", "makefile", "requirements.txt",
}
SKIP = set("""
.git .venv venv env node_modules __pycache__ .pytest_cache .mypy_cache .ruff_cache
.cache .next .nuxt .tox build dist out target coverage htmlcov generated vendor
scratch tmp temp assets screenshots archives artifacts data dataset datasets
raw results benchmark-results benchmark_results raw-results raw_results models weights checkpoints .ollama .aws .ssh .gnupg
.kube .docker .codex .agents
""".split())
SENSITIVE = re.compile(
    r"secret|credential|password|passwd|private[-_.]?key|api[-_.]?key|"
    r"access[-_.]?key|client[-_.]?key|kubeconfig|keyfile|service[-_.]?account|id_rsa|id_ed25519|id_ecdsa|"
    r"(?:^|[._-])(?:env|tokens?|keys?|pem|p12|pfx|netrc|auth)(?:$|[._-])"
)
DIRECTORY = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Document:
    path: str
    language: str
    text: str

    @property
    def line_count(self) -> int:
        return sum(1 for _ in io.StringIO(self.text, newline=""))

    @property
    def content_hash(self) -> str:
        return digest(self.text)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    path: str
    start_line: int
    end_line: int
    text: str
    content_hash: str


def validate_window(chunk_size: int, overlap: int) -> None:
    if not 0 <= overlap < chunk_size:
        raise ValueError("require chunk_size > 0 and 0 <= overlap < chunk_size")


def chunks(doc: Document, chunk_size: int = 40, overlap: int = 10) -> Iterator[Chunk]:
    validate_window(chunk_size, overlap)
    lines = io.StringIO(doc.text, newline="").readlines()
    for offset in range(0, len(lines), chunk_size - overlap):
        end = min(offset + chunk_size, len(lines))
        text = "".join(lines[offset:end])
        content_hash = digest(text)
        identity = json.dumps([doc.path, offset + 1, end, content_hash])
        yield Chunk(digest(identity), doc.path, offset + 1, end, text, content_hash)
        if end == len(lines):
            break


def git(root: Path, *args: str) -> bytes:
    # Do not inherit an alternate Git directory, index or work tree.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.check_output(
        ["git", "-c", "core.fsmonitor=false", *args], cwd=root,
        env=env, stderr=subprocess.DEVNULL,
    )


def inventory(root: Path) -> dict[str, str]:
    marker = root / ".git"
    if marker.is_symlink() or not (marker.is_dir() or marker.is_file()):
        raise ValueError("expected a Git working-tree root")
    if git(root, "rev-parse", "--show-prefix") != b"\n":
        raise ValueError("expected a Git working-tree root")
    entries = {}
    for record in git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if record:
            header, name = record.split(b"\t", 1)
            path = os.fsdecode(name)
            mode = header.split()[0].decode("ascii")
            entries[path] = mode if path not in entries else "conflict"
    return entries


class Excluded(ValueError):
    """Carry only a fixed reason code."""


def classify(path: str, mode: str) -> str:
    parts = path.lower().split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise Excluded("unsafe_path")
    if mode == "120000":
        raise Excluded("symlink")
    if mode not in ("100644", "100755"):
        raise Excluded("non_regular_or_conflict")
    if any(SENSITIVE.search(p) or p.startswith(".env") for p in parts):
        raise Excluded("sensitive_name")
    if any(p in SKIP or p.startswith("checkpoint-") for p in parts):
        raise Excluded("excluded_path")
    name = parts[-1]
    if re.search(r"(?:^|[._-])(?:datasets?|results|generated|min)(?:[._-]|$)", name):
        raise Excluded("artifact")
    if name in {"package-lock.json", "pnpm-lock.yaml"}:
        raise Excluded("artifact")
    if name in FILENAMES:
        return "Config"
    language = EXTENSIONS.get(Path(name).suffix)
    if not language:
        raise Excluded("unsupported_type")
    return language


@contextmanager
def directory(parent: int | None, parts):
    """Pin each directory before opening the next path component."""
    fd = os.open("/" if parent is None else ".", DIRECTORY, dir_fd=parent)
    try:
        for part in parts:
            if stat.S_ISLNK(os.stat(part, dir_fd=fd, follow_symlinks=False).st_mode):
                raise Excluded("symlink")
            child = os.open(part, DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def read_text(root_fd: int, path: str, limit: int, remaining: int) -> tuple[str, int]:
    *parents, name = path.split("/")
    with directory(root_fd, parents) as parent:
        mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
        if stat.S_ISLNK(mode):
            raise Excluded("symlink")
        if not stat.S_ISREG(mode):
            raise Excluded("non_regular_or_conflict")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise Excluded("non_regular_or_conflict")
            if info.st_size > limit:
                raise Excluded("file_limit")
            if info.st_size > remaining:
                raise Excluded("total_limit")
            data = stream.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise Excluded("changed_during_read")
    if re.search(rb"[\x00-\x08\x0b\x0e-\x1f\x7f]", data):
        raise Excluded("binary")
    try:
        return data.decode("utf-8"), len(data)
    except UnicodeDecodeError:
        raise Excluded("invalid_utf8") from None


def scan(root: Path, max_file_bytes: int = FILE_LIMIT,
         max_total_bytes: int = TOTAL_LIMIT) -> tuple[list[Document], Counter]:
    if min(max_file_bytes, max_total_bytes) <= 0:
        raise ValueError("byte limits must be positive")
    root = Path(os.path.abspath(root))
    docs, reasons = [], Counter()
    remaining = max_total_bytes
    with directory(None, root.parts[1:]) as root_fd:
        for path, mode in sorted(inventory(root).items()):
            try:
                language = classify(path, mode)
                text, size = read_text(root_fd, path, max_file_bytes, remaining)
            except Excluded as exc:
                reasons[str(exc)] += 1
            except OSError:
                reasons["unreadable"] += 1
            else:
                docs.append(Document(path, language, text))
                remaining -= size
    return docs, reasons


@contextmanager
def private_output(root: Path, output: Path):
    output = Path(os.path.abspath(output))
    if output.parent != root / "scratch":
        raise ValueError("choose a new directory directly under the repository's scratch/")
    relative = f"scratch/{output.name}/"
    if git(root, "--literal-pathspecs", "ls-files", "-z", "--", relative.rstrip("/")):
        raise ValueError("output directory contains tracked paths")
    with directory(None, root.parts[1:]) as root_fd:
        try:
            os.mkdir("scratch", 0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        with directory(root_fd, ["scratch"]) as scratch:
            git(root, "check-ignore", "-q", "--", relative)
            os.mkdir(output.name, 0o700, dir_fd=scratch)
            with directory(scratch, [output.name]) as dest:
                yield dest


def create_file(parent: int, name: str):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    return os.fdopen(os.open(name, flags, 0o600, dir_fd=parent), "w", encoding="utf-8")


def summarize(docs, reasons, chunk_size, overlap, dest=None):
    validate_window(chunk_size, overlap)
    count = total = longest = 0
    shortest = None
    rows = create_file(dest, "chunk-metadata.jsonl") if dest is not None else nullcontext()
    with rows as stream:
        for doc in docs:
            for chunk in chunks(doc, chunk_size, overlap):
                length = chunk.end_line - chunk.start_line + 1
                count += 1
                total += length
                shortest = min(shortest or length, length)
                longest = max(longest, length)
                if stream is not None:
                    row = {"chunk_id": chunk.chunk_id, "path": chunk.path,
                           "start_line": chunk.start_line, "end_line": chunk.end_line,
                           "content_hash": chunk.content_hash}
                    print(json.dumps(row), file=stream)
    return {
        "candidate_files": len(docs) + sum(reasons.values()),
        "included_files": len(docs),
        "excluded_files": sum(reasons.values()),
        "excluded_by_reason": reasons,
        "included_by_language": Counter(d.language for d in docs),
        "total_lines": sum(d.line_count for d in docs),
        "total_chunks": count,
        "chunk_lines": {"min": shortest, "max": longest or None,
                        "mean": round(total / count, 2) if count else None},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=40)
    parser.add_argument("--overlap", type=int, default=10)
    parser.add_argument("--max-file-bytes", type=int, default=FILE_LIMIT)
    parser.add_argument("--max-total-bytes", type=int, default=TOTAL_LIMIT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = Path(os.path.abspath(args.root))
    try:
        validate_window(args.chunk_size, args.overlap)
        docs, reasons = scan(root, args.max_file_bytes, args.max_total_bytes)
        output = private_output(root, args.output_dir) if args.output_dir else nullcontext()
        with output as dest:
            summary = summarize(docs, reasons, args.chunk_size, args.overlap, dest)
            if dest is not None:
                with create_file(dest, "scan-summary.json") as stream:
                    json.dump(summary, stream, indent=2, sort_keys=True)
                    stream.write("\n")
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, subprocess.CalledProcessError):
        parser.error("check Git repository access and use a fresh, ignored scratch directory")
    for key, value in summary.items():
        print(key.replace("_", " ").capitalize(), end=": ")
        if isinstance(value, dict):
            print(", ".join(f"{k}={v}" for k, v in sorted(value.items())) or "none")
        else:
            print(value)


if __name__ == "__main__":
    main()
