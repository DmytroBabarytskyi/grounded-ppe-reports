"""False alarms per hour on violation-free clips (ROADMAP 1.3), with the event layer of experiments/events.py.

Inputs (from the grounded-ppe-fa kernel): data/fa/preannotation/<clip>.json, data/fa/detections/rfdetr_m_{hh,vest}/,
data/fa/sheets/ (contact sheets, one frame per 3 s) and annotation/fa_review.json, the visual check:
  {"<clip>": {"helmet": "ok|violation|unclear|no_people", "vest": "...", "note": "..."}} -- each violation type is
  scored only on clips whose matching attribute is "ok" (no_helmet on helmet-ok clips, no_vest on vest-ok clips);
  every alarm there is then looked at (a real violation found is reported, not hidden).
Event-layer parameters: those chosen by the cross-validation of experiments/e2_split.py (default tau 0.3,
smoothing 2 s), N swept.

Usage: python experiments/fa.py [--tau 0.3 --smooth 2] [--all]   (--all: score every clip, ignoring the review)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

FA = ev.ROOT / "data" / "fa"
REVIEW = ev.ROOT / "annotation" / "fa_review.json"


def main(tau, win, all_clips):
    ev.TRK, ev.DET = FA / "preannotation", FA / "detections"
    review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
    clips = sorted(p.stem for p in ev.TRK.glob("*.json"))
    ok = {typ: [c for c in clips if all_clips or review.get(c, {}).get(attr) == "ok"] for typ, attr in ev.TYPES.items()}
    hours, alarms = {typ: 0.0 for typ in ev.TYPES}, {typ: {str(n): [] for n in ev.NS} for typ in ev.TYPES}
    for c in sorted(set().union(*ok.values())):
        st, fps, dur = ev.states(c, ["rfdetr_m_hh", "rfdetr_m_vest"], tau)
        st = ev.smooth(st, win)
        for typ, attr in ev.TYPES.items():
            if c not in ok[typ]:
                continue
            hours[typ] += dur / 3600
            for n in ev.NS:
                gap = 0.0 if n == 0 else ev.GAP_S
                for tid, seq in st.items():
                    for t0, t1, ta in ev.events(seq, 0 if attr == "helmet" else 1, n, gap):
                        alarms[typ][str(n)].append({"clip": c, "track": tid, "t0": round(t0, 2), "t1": round(t1, 2),
                                                    "alarm_t": round(ta, 2)})
    res = {"tau": tau, "smooth_s": win, "reviewed": len(review), "clips": {t: len(v) for t, v in ok.items()},
           "video_hours": {t: round(h, 4) for t, h in hours.items()}, "fa_per_hour": {}, "alarms": alarms}
    for typ in ev.TYPES:
        h = hours[typ]
        res["fa_per_hour"][typ] = {n: {"alarms": len(a), "per_hour": round(len(a) / h, 1) if h else None}
                                   for n, a in alarms[typ].items()}
    # every alarm at N=1 was checked by eye (annotation/fa_alarm_review.json): real violations the sheet review
    # missed are not false alarms; uncertain ones are counted as false
    alarm_rev = ev.ROOT / "annotation" / "fa_alarm_review.json"
    if alarm_rev.exists() and not all_clips:
        rev = json.loads(alarm_rev.read_text(encoding="utf-8"))
        for typ in ev.TYPES:
            row, h = res["fa_per_hour"][typ]["1"], hours[typ]
            row["verified_false"] = row["alarms"] - len(rev[typ]["true"])
            row["verified_per_hour"] = round(row["verified_false"] / h, 1) if h else None
    out = ev.ROOT / "results" / f"fa_tau{tau}_sm{win}{'_all' if all_clips else ''}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for typ, rows in res["fa_per_hour"].items():
        print(typ, f"{len(ok[typ])} clips, {hours[typ] * 60:.1f} min:", {n: (v["alarms"], v["per_hour"]) for n, v in rows.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--smooth", type=float, default=2.0)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    main(a.tau, a.smooth, a.all)
