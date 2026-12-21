"""Shared paths and parameters for the annotation pipeline."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # paper workspace
ANN = ROOT / "annotation"
CLIPS_CSV = ANN / "clips.csv"
VIDEO_DIR = ROOT / "data" / "videos"                   # downloaded clips (not committed)
TRACKS_DIR = ROOT / "data" / "preannotation"           # detector + tracker output
TASKS_DIR = ANN / "tasks"                              # sheets for annotators
LABELS_DIR = ANN / "labels"                            # one sub-folder per annotator
ADJ_DIR = ANN / "adjudication"
GT_DIR = ROOT / "data" / "gt"

SAMPLE_DT = 0.5          # seconds between labelled samples of a track
MIN_TRACK_S = 1.0        # shorter tracks are not sent to annotators
CELLS_PER_SHEET = 20     # 4 columns x 5 rows
OVERVIEW_DT = 2.0        # seconds between overview frames
MAX_GAP_S = 1.0          # unclear/absent gap bridged inside one no-helmet episode

HELMET = ("yes", "no", "unclear")
VEST = ("yes", "no", "unclear")


def tkey(t: float) -> str:
    """Canonical sample-time key, one decimal."""
    return f"{round(t, 1):.1f}"


def load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save_json(obj, p: Path) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
