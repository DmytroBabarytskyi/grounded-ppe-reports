"""Vest rule 'torso visible' (README E2, false-alarm analysis): no-vest only for people whose box is not cut by the top
or bottom edge of the frame. Scores the benchmark (all clips, tau 0.3, w 2 s, N 1 s) and the reviewed violation-free
footage; footage alarms are matched to the manual review (annotation/fa_alarm_review.json) by clip, track and time.
Output: results/torso_rule.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

TAU, WIN, N = 0.3, 2.0, 1
ROOT = ev.ROOT
res = {}
for rule in (False, True):
    ev.TORSO_RULE = rule
    ev.TRK, ev.DET = ROOT / "data" / "preannotation", ROOT / "data" / "detections"
    bench = {}
    for name, dirs in (("RF-DETR-M", ["rfdetr_m_hh", "rfdetr_m_vest"]), ("YOLO11s", ["yolo11s_hh", "yolo11s_vest"])):
        v = ev.score(dirs, TAU, win=WIN)["results"]["no_vest"][str(N)]
        bench[name] = {k: v[k] for k in ("recall", "precision", "fa_per_hour", "false_alarms")}
    # violation-free footage
    ev.TRK, ev.DET = ROOT / "data" / "fa" / "preannotation", ROOT / "data" / "fa" / "detections"
    review = json.loads((ROOT / "annotation" / "fa_review.json").read_text(encoding="utf-8"))
    clips = [c for c in sorted(p.stem for p in ev.TRK.glob("*.json")) if review.get(c, {}).get("vest") == "ok"]
    alarms, hours = [], 0.0
    for c in clips:
        st, fps, dur = ev.states(c, ["rfdetr_m_hh", "rfdetr_m_vest"], TAU)
        st = ev.smooth(st, WIN)
        hours += dur / 3600
        for tid, seq in st.items():
            for t0, t1, ta in ev.events(seq, 1, N, ev.GAP_S):
                alarms.append({"clip": c, "track": tid, "alarm_t": round(ta, 2)})
    res[str(rule)] = {"benchmark": bench, "footage": {"alarms": len(alarms), "hours": hours, "list": alarms}}
    print(rule, bench, len(alarms), round(hours * 60, 2))

# match footage alarms to the manual review of the baseline alarms
idx = json.loads((ROOT / "data" / "fa" / "alarm_crops" / "no_vest_N1.json").read_text(encoding="utf-8"))
rev = json.loads((ROOT / "annotation" / "fa_alarm_review.json").read_text(encoding="utf-8"))
print("review keys:", list(rev)[:10])
(ROOT / "results" / "torso_rule.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
