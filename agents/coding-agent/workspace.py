"""Private fixture setup and descriptor-relative reads on Linux/WSL."""

import os
import stat
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ".ch06-1-pricing"
FILES = {
    "README.md": """# Pricing

calculate_total returns the subtotal in cents minus the discount in cents.
Round the discount down to whole cents before subtracting it.
Use nonnegative integer subtotals and integer percentages from 0 through 100.
""",
    "pricing.py": """def calculate_total(subtotal_cents: int, discount_percent: int) -> int:
    discount_cents = subtotal_cents * discount_percent // 100
    return subtotal_cents + discount_cents
""",
    "test_pricing.py": """from pricing import calculate_total


def test_discount():
    assert calculate_total(1000, 20) == 800


def test_rounding():
    assert calculate_total(105, 10) == 95


def test_boundaries():
    assert calculate_total(0, 50) == 0
    assert calculate_total(500, 0) == 500
    assert calculate_total(500, 100) == 0
""",
}
MARKER = b"local-llm-lab pricing fixture v1\n"


class Rejected(Exception):
    """Only fixed, safe reason codes belong here."""


@dataclass(frozen=True)
class Limits:
    file_bytes: int = 65536
    results: int = 50
    output_bytes: int = 8192

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()):
            raise ValueError("Limits must be positive integers")


@contextmanager
def directory(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def create_file(parent, name, data):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def initialize():
    (ROOT / "scratch").mkdir(mode=0o700, exist_ok=True)
    with directory(ROOT / "scratch") as scratch:
        os.mkdir(FIXTURE, 0o700, dir_fd=scratch)
        with directory(FIXTURE, scratch) as root:
            # No inherited Git directory, templates, hooks or caller arguments.
            subprocess.run(
                ["/usr/bin/git", "init", "--quiet", "--template="],
                cwd=f"/proc/self/fd/{root}",
                pass_fds=(root,),
                env={"HOME": "/nonexistent", "GIT_CONFIG_NOSYSTEM": "1"},
                check=True,
                capture_output=True,
            )
            for name, text in FILES.items():
                create_file(root, name, text.encode())
            create_file(root, ".fixture", MARKER)


def read_bytes(root, name, limit):
    info = os.stat(name, dir_fd=root, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise Rejected("unsafe_file")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=root)
    with os.fdopen(fd, "rb") as stream:
        current = os.fstat(fd)
        if not os.path.samestat(info, current) or current.st_nlink != 1:
            raise Rejected("unsafe_file")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise Rejected("file_too_large")
        return data


@contextmanager
def fixture():
    with directory(ROOT / "scratch") as scratch, directory(FIXTURE, scratch) as root:
        info = os.fstat(root)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise Rejected("unsafe_workspace")
        if read_bytes(root, ".fixture", len(MARKER)) != MARKER:
            raise Rejected("invalid_fixture")
        yield root


def lines(root, path, limit):
    if path not in FILES:
        raise Rejected("path_denied")
    try:
        text = read_bytes(root, path, limit).decode("utf-8")
    except UnicodeDecodeError:
        raise Rejected("invalid_text") from None
    if any(not c.isprintable() and c not in "\r\n\t" for c in text):
        raise Rejected("invalid_text")
    return text.splitlines()
