"""E2 without tuning on the test clips: 2-fold cross-validation over clips.

Clips are split into two folds stratified by their number of GT incidents. On the dev fold we pick the event-layer
parameters (score threshold tau, smoothing window, confirmation time N) that maximise the mean F1 of the two
violation types; we report the other fold with those parameters, then swap. Test-fold counts are pooled, so every
clip is scored exactly once by parameters that never saw it.

Usage: python experiments/e2_split.py --det rfdetr_m_hh --det2 rfdetr_m_vest   -> results/e2cv_<dets>.json
"""
import argparse
import json
import random
import statistics
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

TAUS, WINS, NS_SEL = [0.3, 0.4, 0.5], [0.0, 1.0, 2.0], [0.5, 1, 2]


def folds(seed=0):
    cl = []
    for f in sorted(ev.GT.glob("*.json")):
        g = ev.load_json(f)
        cl.append((sum(len(v) for t in ev.TYPES for v in ev.gt_incidents(g, t)[0].values()), f.stem))
    rnd = random.Random(seed)
    rnd.shuffle(cl)
    cl.sort(key=lambda x: x[0])                    # stable: ties stay shuffled
    return [c for i, (_, c) in enumerate(cl) if i % 2 == 0], [c for i, (_, c) in enumerate(cl) if i % 2 == 1]


def counts(r, typ, n):
    v = r["results"][typ][str(n)]
    tp_inc = round((v["recall"] or 0) * v["incidents"])
    tp_ev = v["pred_events"] - v["false_alarms"]
    return {"incidents": v["incidents"], "tp_inc": tp_inc, "pred": v["pred_events"], "tp_ev": tp_ev,
            "fa": v["false_alarms"], "lat": list(v.get("latencies_s", []))}


def summarize(c, hours):
    rec = c["tp_inc"] / c["incidents"] if c["incidents"] else None
    prec = c["tp_ev"] / c["pred"] if c["pred"] else None
    f1 = 2 * rec * prec / (rec + prec) if rec and prec else 0.0
    lat = c.pop("lat", [])
    return {"recall": round(rec, 4), "precision": round(prec, 4) if prec is not None else None, "f1": round(f1, 4),
            "fa_per_hour": round(c["fa"] / hours, 1),
            "median_latency_s": round(statistics.median(lat), 2) if lat else None, **c}


def main(dirs):
    A, B = folds()
    out = {"detections": dirs, "folds": [A, B], "grid": {"tau": TAUS, "smooth_s": WINS, "n_s": NS_SEL}, "runs": []}
    pooled = {t: {} for t in ev.TYPES}
    hours = 0.0
    for dev, test in ((A, B), (B, A)):
        best = None
        for tau, win in product(TAUS, WINS):
            r = ev.score(dirs, tau, win=win, clips=dev)
            for n in NS_SEL:
                f = sum(r["results"][t][str(n)]["f1"] for t in ev.TYPES) / 2
                if best is None or f > best[0]:
                    best = (f, tau, win, n)
        _, tau, win, n = best
        rt = ev.score(dirs, tau, win=win, clips=test)
        hours += rt["video_hours"]
        out["runs"].append({"dev_f1": round(best[0], 4), "tau": tau, "smooth_s": win, "n_s": n,
                            "test": {t: rt["results"][t][str(n)] for t in ev.TYPES},
                            "test_sweep": rt["results"], "test_hours": rt["video_hours"]})
        for t in ev.TYPES:
            for nn in ev.NS:                       # full N sweep at the chosen tau / smoothing
                c = counts(rt, t, nn)
                key = "selected" if nn == n else None
                for k in filter(None, (str(nn), key)):
                    acc = pooled[t].setdefault(k, {x: ([] if x == "lat" else 0) for x in c})
                    for x in c:
                        acc[x] += c[x]
    out["pooled_test"] = {t: {k: summarize(c, hours) for k, c in v.items()} for t, v in pooled.items()}
    out["video_hours"] = round(hours, 4)
    p = ev.ROOT / "results" / f"e2cv_{'+'.join(dirs)}.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out["runs"]:
        print(f"fold: tau={r['tau']} smooth={r['smooth_s']} N={r['n_s']} dev F1={r['dev_f1']}")
    for t, v in out["pooled_test"].items():
        s = v["selected"]
        print(f"{t}: selected  R={s['recall']} P={s['precision']} F1={s['f1']} FA/h={s['fa_per_hour']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--det2")
    a = ap.parse_args()
    main([d for d in (a.det, a.det2) if d])
