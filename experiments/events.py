"""Event layer and experiment E2: per-frame PPE state of each tracked person -> violation events -> scores.

Per frame, each PPE detection is given to one tracked person: helmet / head boxes by their centre falling in the
person's head zone (top of the box), vest boxes in the torso zone; among several candidate persons the one whose
zone centre is nearest wins. Person state per frame:
  helmet: 'no'  if the best head conf >= tau and beats the best helmet conf; 'yes' if the best helmet conf >= tau
          and beats head; otherwise unknown;
  vest:   'yes' if the best vest conf >= tau; 'no' if no vest >= tau and the person box is tall enough to show a
          torso (MIN_BODY_H px); otherwise unknown.
A violation event is a run of 'no' on one track where unknown gaps up to GAP_S are bridged and a 'yes' ends the
run; it is confirmed once it has lasted N seconds (alarm time = start + N). N = 0 with GAP_S = 0 is the frame-level
baseline (every run of 'no' frames raises an alarm).

Scoring against data/gt (per person, per type):
  GT incidents = GT events of one person and type merged across gaps that are only 'unclear' (ignore) time.
  A predicted event on a track of GT person P matches an incident of P of the same type if they overlap in time.
  Predicted events lying entirely inside ignore time of P are neutral. Predicted events on tracks that the
  annotators judged not to be a person count as false alarms; on tracks too short to annotate they are neutral.
  Reported: incident recall, event precision, F1, false alarms per hour of video, median alarm latency.

Usage: python experiments/events.py --det yolo11s [--det2 rfdetr_m_vest] [--tau 0.4] [--out results/e2_<name>.json]
  --det  a folder under data/detections with helmet/head (and maybe vest) classes; --det2 an optional second
  folder (e.g. the vest model) whose classes are merged in.
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DET, TRK, GT, LAB = ROOT / "data" / "detections", ROOT / "data" / "preannotation", ROOT / "data" / "gt", \
    ROOT / "annotation" / "labels"
HEAD_ZONE = (-0.10, 0.35)       # fractions of the person box height, from its top
TORSO_ZONE = (0.15, 0.75)
MIN_BODY_H = 120                # px: shorter person boxes give vest 'unknown', not 'no'
GAP_S = 1.0
NS = [0, 0.5, 1, 2, 3, 5]
TORSO_RULE = False              # vest "no" only for people seen whole: box not cut by the top or bottom frame edge
SAMPLE_FPS = None               # analyse only this many frames per second (None = every frame); tracks stay as given
TYPES = {"no_helmet": "helmet", "no_vest": "vest"}


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def frame_detections(clip, dirs):
    by_f = defaultdict(list)                      # frame -> [(class_name, conf, x1, y1, x2, y2)]
    for d in dirs:
        j = load_json(DET / d / f"{clip}.json")
        names = j["classes"]
        for f, c, s, *b in j["detections"]:
            by_f[f].append((names[c], s, *b))
    return by_f


def zone(box, z):
    x1, y1, x2, y2 = box
    h = y2 - y1
    return x1, y1 + z[0] * h, x2, y1 + z[1] * h


def assign(dets, tracks_in_frame, cls, z):
    """Best conf per track for detections of class cls whose centre lies in the track's zone z."""
    best = {}
    for name, s, x1, y1, x2, y2 in dets:
        if name != cls:
            continue
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cand = []
        for tid, box in tracks_in_frame.items():
            zx1, zy1, zx2, zy2 = zone(box, z)
            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                cand.append((abs(cx - (zx1 + zx2) / 2) + abs(cy - (zy1 + zy2) / 2), tid))
        if cand:
            tid = min(cand)[1]
            best[tid] = max(best.get(tid, 0.0), s)
    return best


def states(clip, dirs, tau):
    pre = load_json(TRK / f"{clip}.json")
    fps = pre["fps"]
    by_frame = defaultdict(dict)
    for tid, rows in pre["tracks"].items():
        for f, x1, y1, x2, y2, *_ in rows:
            by_frame[f][tid] = (x1, y1, x2, y2)
    dets = frame_detections(clip, dirs)
    st = defaultdict(list)                        # tid -> [(t, helmet_state, vest_state)]
    keep, next_t = [], 0.0
    for f in sorted(by_frame):
        if SAMPLE_FPS is None or f / fps >= next_t - 1e-9:
            keep.append(f)
            next_t = (next_t if SAMPLE_FPS is None else next_t + 1.0 / SAMPLE_FPS)
    for f in keep:
        tr = by_frame[f]
        d = dets.get(f, [])
        hel, head = assign(d, tr, "helmet", HEAD_ZONE), assign(d, tr, "head", HEAD_ZONE)
        vest = assign(d, tr, "vest", TORSO_ZONE)
        for tid, box in tr.items():
            h, hd = hel.get(tid, 0.0), head.get(tid, 0.0)
            hs = "no" if hd >= tau and hd > h else ("yes" if h >= tau and h >= hd else None)
            v = vest.get(tid, 0.0)
            whole = not TORSO_RULE or (box[1] > 0.01 * pre["height"] and box[3] < 0.99 * pre["height"])
            vs = "yes" if v >= tau else ("no" if box[3] - box[1] >= MIN_BODY_H and whole else None)
            st[tid].append((f / fps, hs, vs))
    return st, fps, pre["frames"] / fps


def smooth(st, win):
    """Majority vote of the known states within +-win/2 s, per track and attribute (ties and no votes -> unknown)."""
    if not win:
        return st
    out = {}
    for tid, seq in st.items():
        ts = [x[0] for x in seq]
        res, lo, hi = [], 0, 0
        for i, t in enumerate(ts):
            while ts[lo] < t - win / 2 - 1e-9:
                lo += 1
            while hi < len(ts) and ts[hi] <= t + win / 2 + 1e-9:
                hi += 1
            row = [t]
            for ai in (1, 2):
                w = [x[ai] for x in seq[lo:hi]]
                y, n = w.count("yes"), w.count("no")
                row.append("yes" if y > n else ("no" if n > y else None))
            res.append(tuple(row))
        out[tid] = res
    return out


def events(seq, attr_i, n, gap):
    """seq: [(t, helmet, vest)] in time order -> [(t0, t1, alarm_t)] confirmed runs of 'no'."""
    out, run, last_no = [], None, None
    for t, *s in seq:
        v = s[attr_i]
        if v == "no":
            if run is not None and t - last_no > gap + 1e-6:
                out.append((run, last_no))
                run = None
            if run is None:
                run = t
            last_no = t
        elif v == "yes" and run is not None:
            out.append((run, last_no))
            run = None
    if run is not None:
        out.append((run, last_no))
    return [(a, b, a + n) for a, b in out if b - a >= n - 1e-6]


def gt_incidents(gt, typ):
    attr = TYPES[typ]
    ign = defaultdict(list)
    for g in gt["ignore"]:
        if g["attr"] == attr:
            ign[g["person"]].append((g["t0"], g["t1"]))
    inc = defaultdict(list)
    for e in sorted((e for e in gt["events"] if e["type"] == typ), key=lambda e: (e["person"], e["t0"])):
        p = inc[e["person"]]
        if p and all(any(a <= x <= b + 1e-6 for a, b in ign[e["person"]]) for x in _grid(p[-1][1], e["t0"])):
            p[-1] = (p[-1][0], e["t1"])
        else:
            p.append((e["t0"], e["t1"]))
    return inc, ign


def _grid(a, b, dt=0.5):
    n = int(round((b - a) / dt))
    return [a + (k + 0.5) * dt for k in range(max(n, 0))]


def non_person_tracks(clip):
    out = set()
    for d in LAB.iterdir():
        f = d / f"{clip}.json"
        if f.exists():
            for tid, tr in load_json(f)["tracks"].items():
                if tr.get("is_person") is False:
                    out.add(tid)
    gt = load_json(GT / f"{clip}.json")
    persons = {str(t) for p in gt["persons"] for t in p["tracks"]}
    return out - persons


def score(dirs, tau, gap_frame=0.0, win=0.0, clips=None):
    clips = sorted(clips or (p.stem for p in GT.glob("*.json")))
    hours = 0.0
    res = {typ: {} for typ in TYPES}
    per = {}
    for c in clips:
        st, fps, dur = states(c, dirs, tau)
        st = smooth(st, win)
        per[c] = (st, load_json(GT / f"{c}.json"), non_person_tracks(c))
        hours += dur / 3600
    for typ, attr in TYPES.items():
        ai = 0 if attr == "helmet" else 1
        for n in NS:
            gap = gap_frame if n == 0 else GAP_S
            tp_inc = n_inc = fp = tp_ev = neutral = 0
            lat = []
            for c, (st, gt, nonp) in per.items():
                inc, ign = gt_incidents(gt, typ)
                tr2p = {str(t): p["person"] for p in gt["persons"] for t in p["tracks"]}
                hit = set()
                for tid, seq in st.items():
                    for t0, t1, ta in events(seq, ai, n, gap):
                        p = tr2p.get(tid)
                        if p is None:
                            if tid in nonp:
                                fp += 1
                            else:
                                neutral += 1
                            continue
                        m = [k for k, (a, b) in enumerate(inc[p]) if t0 <= b + 0.25 and t1 >= a - 0.25]
                        if m:
                            tp_ev += 1
                            for k in m:
                                if (p, k) not in hit:
                                    hit.add((p, k))
                                    lat.append(max(0.0, ta - inc[p][k][0]))
                        elif all(any(a - 0.25 <= x <= b + 0.25 for a, b in ign[p]) for x in (t0, t1)):
                            neutral += 1
                        else:
                            fp += 1
                n_inc += sum(len(v) for v in inc.values())
                tp_inc += len(hit)
            prec = tp_ev / (tp_ev + fp) if tp_ev + fp else None
            rec = tp_inc / n_inc if n_inc else None
            f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
            res[typ][str(n)] = {"incidents": n_inc, "recall": round(rec, 4) if rec is not None else None,
                                "pred_events": tp_ev + fp, "precision": round(prec, 4) if prec is not None else None,
                                "f1": round(f1, 4), "false_alarms": fp, "fa_per_hour": round(fp / hours, 1),
                                "neutral": neutral,
                                "median_latency_s": round(statistics.median(lat), 2) if lat else None,
                                "latencies_s": [round(x, 2) for x in lat]}
    return {"detections": dirs, "tau": tau, "gap_s": GAP_S, "smooth_s": win, "video_hours": round(hours, 4), "results": res}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--det2")
    ap.add_argument("--tau", type=float, default=0.4)
    ap.add_argument("--smooth", type=float, default=0.0, help="majority-vote window, s (0 = off)")
    ap.add_argument("--out")
    a = ap.parse_args()
    r = score([d for d in (a.det, a.det2) if d], a.tau, win=a.smooth)
    out = Path(a.out) if a.out else ROOT / "results" / (f"e2_{'+'.join(r['detections'])}_tau{a.tau}"
                                                        + (f"_sm{a.smooth}" if a.smooth else "") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    for typ, rows in r["results"].items():
        print(typ)
        for n, v in rows.items():
            print(f"  N={n:>3}s  R={v['recall']}  P={v['precision']}  F1={v['f1']}  FA/h={v['fa_per_hour']}"
                  f"  events={v['pred_events']}  lat={v['median_latency_s']}")
