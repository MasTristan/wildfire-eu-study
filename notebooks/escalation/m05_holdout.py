"""Lock of the 2024-2025 holdout (section 9).

Reading the holdout target or scoring holdout years needs a `Token`, which only
`open_single_pass` hands out: on an explicit flag, when no output folder of an
earlier pass exists, after the preflight checks. `seal` creates that folder at
the very end, before any metric is shown: from then on a second pass is refused.
A run that stops earlier leaves no folder and may be started again; every start
is logged so that the verdict can say so.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import common

PASS_DIR = common.OUT / "holdout"
MARKER = "SINGLE_PASS.json"
_ISSUED = object()


class HoldoutLocked(RuntimeError):
    pass


class Token:
    """Proof that the single pass was opened. Built only by `open_single_pass`."""

    def __init__(self, out_dir: Path, attempts: int, key: object):
        if key is not _ISSUED:
            raise HoldoutLocked("a holdout token is only issued by open_single_pass")
        self.out_dir = out_dir
        self.attempts = attempts


def attempts_log(out_dir: Path) -> Path:
    return out_dir.parent / f"{out_dir.name}_attempts.csv"


def open_single_pass(single_pass: bool, preflight: Callable[[], str], out_dir: Path = PASS_DIR) -> Token:
    """Open the one pass; `preflight` raises on any unmet prerequisite and returns the commit."""
    if not single_pass:
        raise HoldoutLocked("the holdout is only scored with the explicit --single-pass flag")
    if out_dir.exists():
        raise HoldoutLocked(f"second pass refused: {out_dir} already exists")
    commit = preflight()
    log = attempts_log(out_dir)
    log.parent.mkdir(parents=True, exist_ok=True)
    lines = log.read_text(encoding="utf-8").splitlines() if log.exists() else ["started_utc,commit"]
    lines.append(f"{datetime.now(UTC).isoformat(timespec='seconds')},{commit}")
    log.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return Token(out_dir, len(lines) - 1, _ISSUED)


def require_open(years: Iterable[int], token: Token | None) -> None:
    locked = sorted(set(int(a) for a in years) & set(common.HOLDOUT_YEARS))
    if locked and not isinstance(token, Token):
        raise HoldoutLocked(f"holdout years {locked} cannot be scored outside the single pass")


def seal(token: Token, writers: Mapping[str, Callable[[Path], object]]) -> Path:
    """Create the output folder with its marker, then write every output. Fails if it exists."""
    try:
        token.out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise HoldoutLocked(f"second pass refused: {token.out_dir} already exists") from error
    marker = {"sealed_utc": datetime.now(UTC).isoformat(timespec="seconds"), "attempts": token.attempts}
    (token.out_dir / MARKER).write_text(json.dumps(marker, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, write in writers.items():
        write(token.out_dir / name)
    return token.out_dir


def pushed_commit(repo: Path = common.ROOT) -> str:
    """HEAD of a clean tree that is already on a remote branch (section 9, step 3)."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)
        return done.stdout.strip()

    if git("status", "--porcelain"):
        raise HoldoutLocked("the git tree is not clean: commit everything first")
    commit = git("rev-parse", "HEAD")
    if not git("branch", "--remotes", "--contains", commit):
        raise HoldoutLocked(f"commit {commit[:7]} is on no remote branch: push it first")
    return commit
