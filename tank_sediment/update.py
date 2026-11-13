"""Keep an installed copy of the app up to date from its Git repository.

Each start, the app asks the repository it was cloned from for newer
commits and pulls them. A copy with no Git folder, no network or local edits
is left alone, so the app always starts.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_ENV = "TANK_SEDIMENT_NO_UPDATE"


def _git(root: Path, *args: str, timeout: float = 20) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=timeout,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},  # never stop to ask for a password
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def pull_updates(root: Path = REPO_ROOT, fetch_timeout: float = 12) -> dict:
    """Bring the copy at `root` up to date. Never raises.

    Returns a dict with `status`:
      updated      new commits pulled (`summary`, `requirements_changed`)
      current      already the newest version
      skipped      nothing done, `reason` says why
    """
    try:
        if not (root / ".git").exists():
            return {"status": "skipped", "reason": "this copy is not a Git clone, so it cannot update itself"}
        if shutil.which("git") is None:
            return {"status": "skipped", "reason": "Git is not installed"}
        if _git(root, "rev-parse", "--abbrev-ref", "@{upstream}").returncode != 0:
            return {"status": "skipped", "reason": "this branch does not follow a remote branch"}
        fetch = _git(root, "fetch", "--quiet", timeout=fetch_timeout)
        if fetch.returncode != 0:
            return {"status": "skipped", "reason": "the repository could not be reached"}
        head = _git(root, "rev-parse", "HEAD").stdout.strip()
        remote = _git(root, "rev-parse", "@{upstream}").stdout.strip()
        if head == remote:
            return {"status": "current"}
        if _git(root, "merge-base", "--is-ancestor", "HEAD", "@{upstream}").returncode != 0:
            return {"status": "skipped", "reason": "this copy has commits of its own. Run git pull yourself"}
        if _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip():
            return {"status": "skipped", "reason": "a newer version exists, but files here were edited. Commit or undo the edits, then run git pull"}
        before = _digest(root / "requirements.txt")
        pull = _git(root, "merge", "--ff-only", "--quiet", "@{upstream}", timeout=60)
        if pull.returncode != 0:
            return {"status": "skipped", "reason": "the update could not be applied: " + pull.stderr.strip()[:200]}
        log = _git(root, "log", "--format=%s", f"{head}..HEAD").stdout.strip().splitlines()
        return {
            "status": "updated",
            "summary": log,
            "requirements_changed": _digest(root / "requirements.txt") != before,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "skipped", "reason": f"update check failed ({type(exc).__name__})"}


def self_update(argv: list[str]) -> None:
    """Update, then restart the app so the new code runs. Called before anything else."""
    if os.environ.get(SKIP_ENV) or "--no-update" in argv:
        return
    result = pull_updates()
    if result["status"] == "skipped":
        if "newer version exists" in result["reason"] or "commits of its own" in result["reason"]:
            print(f"update: {result['reason']}", file=sys.stderr)
        return
    if result["status"] != "updated":
        return
    print(f"update: pulled {len(result['summary'])} change(s) from the repository:")
    for line in result["summary"][:8]:
        print(f"  - {line}")
    if result["requirements_changed"]:
        print("update: installing new requirements...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_ROOT / "requirements.txt")])
    # run the new code in a fresh interpreter, with updating switched off so it cannot loop
    code = subprocess.call([sys.executable, "-m", "tank_sediment", *argv], env={**os.environ, SKIP_ENV: "1"})
    sys.exit(code)
