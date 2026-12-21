"""E2 extras for the paper (all 36 clips, descriptive, not cross-validated):
  grid    tau x smoothing at N = 1 s for RF-DETR-M: what smoothing and the threshold do
  fps     analysed frame rate (every frame, 10, 5, 3, 2, 1 fps) at the cross-validated parameters (tau 0.3,
          smoothing 2 s, N 1 s): how many detector calls per second a camera really needs. Tracks are the ones
          computed at full frame rate, so tracker behaviour at a low rate is not tested.
Output: results/e2_extra.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

RF = ["rfdetr_m_hh", "rfdetr_m_vest"]
YO = ["yolo11s_hh", "yolo11s_vest"]


def row(r, n="1"):
    return {t: {k: r["results"][t][n][k] for k in ("recall", "precision", "f1", "fa_per_hour", "false_alarms",
                                                    "pred_events", "median_latency_s")} for t in ev.TYPES}


out = {"grid": [], "fps": []}
for tau in (0.3, 0.4, 0.5):
    for win in (0.0, 1.0, 2.0, 3.0):
        r = ev.score(RF, tau, win=win)
        out["grid"].append({"tau": tau, "smooth_s": win, **row(r)})
        print("grid", tau, win, {t: (v["recall"], v["precision"], v["fa_per_hour"]) for t, v in row(r).items()})
for dets, name in ((RF, "rfdetr_m"), (YO, "yolo11s")):
    for fps in (None, 10, 5, 3, 2, 1):
        ev.SAMPLE_FPS = fps
        r = ev.score(dets, 0.3, win=2.0)
        out["fps"].append({"model": name, "fps": fps or "all", **row(r)})
        print("fps", name, fps, {t: (v["recall"], v["precision"], v["fa_per_hour"]) for t, v in row(r).items()})
ev.SAMPLE_FPS = None
(ev.ROOT / "results" / "e2_extra.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
