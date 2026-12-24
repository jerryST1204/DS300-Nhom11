"""Ghi nhận môi trường khi chạy Validation kể cả với bản ZIP không có Git."""
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import platform
import subprocess

from recommendation.final_eval import ROOT, RECOMMENDATION, fingerprints


def runtime_info():
    packages = {}
    for line in (RECOMMENDATION / "requirements-tested.txt").read_text(encoding="utf8").splitlines():
        if "==" in line:
            name = line.split("==")[0]
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()

    commit = dirty = None
    if (ROOT / ".git").exists():
        try:
            commit = git("rev-parse", "HEAD")
            dirty = bool(git("status", "--porcelain", "--", "recommendation", "load_data.py",
                             "scripts/validate.py"))
        except (OSError, subprocess.CalledProcessError):
            pass
    return {"recorded_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "system": platform.system(),
            "architecture": platform.machine(), "packages": packages,
            "code_commit": commit, "working_tree_dirty": dirty,
            "source_sha256": fingerprints()}
