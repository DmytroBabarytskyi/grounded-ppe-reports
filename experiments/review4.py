"""CPU analyses requested in the fourth review round. Output: results/review4.json

1. cv_repeat: stability of the event-layer selection -- 5 repetitions of 2-fold cross-validation over clips (seeds
   0..4, same stratification as e2_split.py) and leave-one-clip-out, for RF-DETR-M and YOLO11s.
2. footage: false alarms on violation-free footage at the operating point (tau 0.3, w 2 s, N 1 s) with a clip-level
   bootstrap interval, per video hour and per person-hour, for: confirmation only, + 30 s per-track cooldown,
   + visibility rule, + both. Alarms the manual review found to be real violations are excluded (matched by clip,
   track and alarm time to annotation/fa_alarm_review.json).
3. benchmark_combined: the same four variants on the benchmark (all clips, operating point).
"""
import json
import random
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402
import e2_split as cv  # noqa: E402

ROOT = ev.ROOT
OUT = {}
RF, YO = ["rfdetr_m_hh", "rfdetr_m_vest"], ["yolo11s_hh", "yolo11s_vest"]
CLIPS = sorted(p.stem for p in ev.GT.glob("*.json"))

_orig_states, _cache = ev.states, {}


def cached_states(clip, dirs, tau):
    k = (clip, tuple(dirs), tau, ev.TORSO_RULE, str(ev.TRK))
    if k not in _cache:
        _cache[k] = _orig_states(clip, dirs, tau)
    return _cache[k]


ev.states = cached_states


# ---------------------------------------------------------------- 1. repeated cross-validation
def per_clip_counts(dirs):
    tab = {}
    for c in CLIPS:
        for tau, win in product(cv.TAUS, cv.WINS):
            r = ev.score(dirs, tau, win=win, clips=[c])
            tab[(c, tau, win)] = (r["video_hours"], {t: {str(n): cv.counts(r, t, n) for n in ev.NS} for t in ev.TYPES})
    return tab


def agg(tab, clips, tau, win, n):
    out, hours = {}, 0.0
    for c in clips:
        h, cnt = tab[(c, tau, win)]
        hours += h
        for t in ev.TYPES:
            a = out.setdefault(t, {"incidents": 0, "tp_inc": 0, "pred": 0, "tp_ev": 0, "fa": 0})
            for k in a:
                a[k] += cnt[t][str(n)][k]
    return out, hours


def f1(a):
    r = a["tp_inc"] / a["incidents"] if a["incidents"] else 0
    p = a["tp_ev"] / a["pred"] if a["pred"] else 0
    return 2 * r * p / (r + p) if r and p else 0.0


def select(tab, dev):
    best = None
    for tau, win, n in product(cv.TAUS, cv.WINS, cv.NS_SEL):
        a, _ = agg(tab, dev, tau, win, n)
        f = sum(f1(a[t]) for t in ev.TYPES) / 2
        if best is None or f > best[0] + 1e-12:
            best = (f, tau, win, n)
    return best[1:]


def run_cv(tab, splits):
    pooled, hours, params = {t: {"incidents": 0, "tp_inc": 0, "pred": 0, "tp_ev": 0, "fa": 0} for t in ev.TYPES}, 0.0, []
    for dev, test in splits:
        tau, win, n = select(tab, dev)
        params.append((tau, win, n))
        a, h = agg(tab, test, tau, win, n)
        hours += h
        for t in ev.TYPES:
            for k in pooled[t]:
                pooled[t][k] += a[t][k]
    res = {t: {"recall": round(v["tp_inc"] / v["incidents"], 3), "precision": round(v["tp_ev"] / v["pred"], 3),
               "fa_per_hour": round(v["fa"] / hours, 1), "f1": round(f1(v), 3)} for t, v in pooled.items()}
    return res, params


cvr = {}
for name, dirs in (("RF-DETR-M", RF), ("YOLO11s", YO)):
    tab = per_clip_counts(dirs)
    reps = []
    for seed in range(5):
        A, B = cv.folds(seed)
        res, params = run_cv(tab, [(A, B), (B, A)])
        reps.append({"seed": seed, "params": params, **res})
    loo, lp = run_cv(tab, [([x for x in CLIPS if x != c], [c]) for c in CLIPS])
    from collections import Counter
    cvr[name] = {"repeats": reps, "loo": loo, "loo_params": Counter(map(str, lp)).most_common()}
    for t in ev.TYPES:
        rs = [r[t]["recall"] for r in reps]
        fs = [r[t]["fa_per_hour"] for r in reps]
        cvr[name][f"{t}_range"] = {"recall": [min(rs), max(rs)], "fa_per_hour": [min(fs), max(fs)],
                                   "recall_mean": round(sum(rs) / 5, 3), "fa_mean": round(sum(fs) / 5, 1)}
    print(name, {t: cvr[name][f"{t}_range"] for t in ev.TYPES}, "LOO", loo, cvr[name]["loo_params"][:3])
OUT["cv_repeat"] = cvr

# ---------------------------------------------------------------- 2./3. footage and benchmark variants
TAU, WIN, N, CD = 0.3, 2.0, 1, 30.0


def track_alarms(seq, ai, cooldown):
    out, last = [], -1e9
    for t0, t1, ta in ev.events(seq, ai, N, ev.GAP_S):
        if ta - last < cooldown:
            continue
        last = ta
        out.append((t0, t1, ta))
    return out


def person_hours(st):
    return sum(seq[-1][0] - seq[0][0] for seq in st.values() if seq) / 3600


def boot(per_clip, n=5000, seed=0):
    rnd, rates = random.Random(seed), []
    for _ in range(n):
        s = [per_clip[rnd.randrange(len(per_clip))] for _ in per_clip]
        h = sum(x[1] for x in s)
        rates.append(sum(x[0] for x in s) / h if h else 0)
    rates.sort()
    return round(rates[int(0.025 * n)], 1), round(rates[int(0.975 * n) - 1], 1)


ev.TRK, ev.DET = ROOT / "data" / "fa" / "preannotation", ROOT / "data" / "fa" / "detections"
review = json.loads((ROOT / "annotation" / "fa_review.json").read_text(encoding="utf-8"))
alarm_rev = json.loads((ROOT / "annotation" / "fa_alarm_review.json").read_text(encoding="utf-8"))
fa_clips = sorted(p.stem for p in ev.TRK.glob("*.json"))
foot = {}
for typ, attr in ev.TYPES.items():
    ai = 0 if attr == "helmet" else 1
    crops = json.loads((ROOT / "data" / "fa" / "alarm_crops" / f"{typ}_N1.json").read_text(encoding="utf-8"))
    true_keys = {(crops[i]["clip"], crops[i]["track"], crops[i]["alarm_t"]) for i in alarm_rev[typ]["true"]}
    clips = [c for c in fa_clips if review.get(c, {}).get(attr) == "ok"]
    rows = {}
    for rule, cd in ((False, 0.0), (False, CD), (True, 0.0), (True, CD)):
        ev.TORSO_RULE = rule
        per_clip, alarms, ph = [], [], 0.0
        for c in clips:
            st, fps, dur = ev.states(c, RF, TAU)
            st = ev.smooth(st, WIN)
            ph += person_hours(st)
            k = 0
            for tid, seq in st.items():
                for t0, t1, ta in track_alarms(seq, ai, cd):
                    key = (c, tid, round(ta, 2))
                    alarms.append(key)
                    k += key not in true_keys
            per_clip.append((k, dur / 3600))
        fa, hours = sum(x[0] for x in per_clip), sum(x[1] for x in per_clip)
        if not rule and not cd:
            assert [(a["clip"], a["track"], a["alarm_t"]) for a in crops] == alarms, "alarm order differs from crops"
        top = sorted(((x[0], c) for x, c in zip(per_clip, clips)), reverse=True)[:3]
        rows[f"rule{int(rule)}_cd{int(cd)}"] = {"alarms": len(alarms), "false": fa, "hours": round(hours, 4),
                                                "per_hour": round(fa / hours, 1), "boot_ci": boot(per_clip),
                                                "person_hours": round(ph, 3), "per_person_hour": round(fa / ph, 1),
                                                "top_clips": top}
    foot[typ] = rows
    print(typ, rows)
ev.TORSO_RULE = False
OUT["footage"] = foot

ev.TRK, ev.DET = ROOT / "data" / "preannotation", ROOT / "data" / "detections"
bench = {}
for rule, cd in ((False, 0.0), (False, CD), (True, 0.0), (True, CD)):
    ev.TORSO_RULE = rule
    row, hours, ph = {}, 0.0, 0.0
    data = {}
    for c in CLIPS:
        st, fps, dur = ev.states(c, RF, TAU)
        st = ev.smooth(st, WIN)
        data[c] = (st, ev.load_json(ev.GT / f"{c}.json"), ev.non_person_tracks(c))
        hours += dur / 3600
        ph += person_hours(st)
    for typ, attr in ev.TYPES.items():
        ai = 0 if attr == "helmet" else 1
        hit, n_inc, fa = set(), 0, 0
        for c, (st, gt, nonp) in data.items():
            inc, ign = ev.gt_incidents(gt, typ)
            n_inc += sum(len(v) for v in inc.values())
            tr2p = {str(t): p["person"] for p in gt["persons"] for t in p["tracks"]}
            for tid, seq in st.items():
                for t0, t1, ta in track_alarms(seq, ai, cd):
                    p = tr2p.get(tid)
                    if p is None:
                        fa += tid in nonp
                        continue
                    m = [k for k, (a, b) in enumerate(inc[p]) if t0 <= b + 0.25 and t1 >= a - 0.25]
                    if m:
                        hit.update((c, p, k) for k in m)
                    elif not all(any(a - 0.25 <= x <= b + 0.25 for a, b in ign[p]) for x in (t0, t1)):
                        fa += 1
        row[typ] = {"recall": round(len(hit) / n_inc, 3), "fa": fa, "fa_per_hour": round(fa / hours, 1),
                    "fa_per_person_hour": round(fa / ph, 1)}
    row["person_hours"] = round(ph, 3)
    bench[f"rule{int(rule)}_cd{int(cd)}"] = row
    print("bench", rule, cd, row)
ev.TORSO_RULE = False
OUT["benchmark_combined"] = bench

(ROOT / "results" / "review4.json").write_text(json.dumps(OUT, indent=1), encoding="utf-8")
print("saved")
