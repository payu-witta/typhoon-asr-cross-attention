from __future__ import annotations
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOSTING_DIR = REPO_ROOT / "boosting"
RESEARCH_DIR = REPO_ROOT / "research"
SPLITS_DIR = RESEARCH_DIR / "splits"
RESULTS_DIR = RESEARCH_DIR / "results"
WORK_DIR = Path(os.environ.get("TYPHOON_WORK_DIR", str(REPO_ROOT / ".work")))
ACOUSTICS_CACHE = WORK_DIR / "acoustics"
ARTIFACTS_DIR = WORK_DIR / "artifacts"
CHECKPOINTS_DIR = WORK_DIR / "checkpoints"
SECONDARY_TRACES_DIR = WORK_DIR / "secondary_traces"
SCORER_PYTHON = os.environ.get("TYPHOON_SCORER_PYTHON", sys.executable)


def ensure_repo_paths():
    for p in (str(BOOSTING_DIR), str(REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
