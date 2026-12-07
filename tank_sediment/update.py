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
        # git writes commit subjects in UTF-8; the Windows default code page would garble "análise"
        ["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},  # never stop to ask for a password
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
            return {"status": "skipped", "reason": "esta cópia não é um clone do Git, então não se atualiza sozinha"}
        if shutil.which("git") is None:
            return {"status": "skipped", "reason": "o Git não está instalado"}
        if _git(root, "rev-parse", "--abbrev-ref", "@{upstream}").returncode != 0:
            return {"status": "skipped", "reason": "este ramo não acompanha um ramo remoto"}
        fetch = _git(root, "fetch", "--quiet", timeout=fetch_timeout)
        if fetch.returncode != 0:
            return {"status": "skipped", "reason": "não foi possível acessar o repositório"}
        head = _git(root, "rev-parse", "HEAD").stdout.strip()
        remote = _git(root, "rev-parse", "@{upstream}").stdout.strip()
        if head == remote:
            return {"status": "current"}
        if _git(root, "merge-base", "--is-ancestor", "HEAD", "@{upstream}").returncode != 0:
            return {"status": "skipped", "warn": True, "reason": "esta cópia tem commits próprios. Rode git pull você mesmo"}
        if _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip():
            return {"status": "skipped", "warn": True, "reason": "há uma versão nova, mas arquivos desta pasta foram editados. Faça commit ou desfaça as edições e rode git pull"}
        before = _digest(root / "requirements.txt")
        pull = _git(root, "merge", "--ff-only", "--quiet", "@{upstream}", timeout=60)
        if pull.returncode != 0:
            return {"status": "skipped", "reason": "não foi possível aplicar a atualização: " + pull.stderr.strip()[:200]}
        log = _git(root, "log", "--format=%s", f"{head}..HEAD").stdout.strip().splitlines()
        return {
            "status": "updated",
            "summary": log,
            "requirements_changed": _digest(root / "requirements.txt") != before,
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "skipped", "reason": f"a verificação de atualização falhou ({type(exc).__name__})"}


def self_update(argv: list[str]) -> None:
    """Update, then restart the app so the new code runs. Called before anything else."""
    if os.environ.get(SKIP_ENV) or "--no-update" in argv:
        return
    result = pull_updates()
    if result["status"] == "skipped":
        if result.get("warn"):
            print(f"atualização: {result['reason']}", file=sys.stderr)
        return
    if result["status"] != "updated":
        return
    print(f"atualização: {len(result['summary'])} mudança(s) baixada(s) do repositório:")
    for line in result["summary"][:8]:
        print(f"  - {line}")
    if result["requirements_changed"]:
        print("atualização: instalando as novas dependências...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REPO_ROOT / "requirements.txt")])
    # run the new code in a fresh interpreter, with updating switched off so it cannot loop
    code = subprocess.call([sys.executable, "-m", "tank_sediment", *argv], env={**os.environ, SKIP_ENV: "1"})
    sys.exit(code)
