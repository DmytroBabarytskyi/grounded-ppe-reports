"""Verifier robustness (README E4): inject one known error type at a time into correct claims and measure how many
the verifier catches. Correct claims are the template claims of the ground-truth event logs (36 camera units and 12
three-camera shift units). A corrupted claim that happens to coincide with another real fact of the log is not
counted as an error: each corrupted claim is judged independently against the ground truth (reports.judge, the
scorer of E3) and split into 'false' or 'neutral' (a real error, e.g. a
track that does not exist: catch rate) and 'still true' (e.g. a compliant interval shortened
inside the track, or violation bounds moved but still overlapping the incident: the verifier, which demands bounds
within 0.6 s of the log, may drop these; reported as its strictness). Output: results/verifier_robustness.json
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reports as R  # noqa: E402

rnd = random.Random(0)
us = R.add_protected(R.units([R.log_from_gt(c) for c in R.clips()]), {"source": "gt"})


def other_track(u, c):
    cam = next(x for x in u["cameras"] if x["camera"] == c["camera"])
    tr = [t["track"] for t in cam["tracks"] if t["track"] != c["track"]]
    return rnd.choice(tr) if tr else None


def corrupt(kind_err, c, u):
    d = dict(c)
    k = c["kind"]
    if kind_err == "unknown track" and k in ("violation", "compliant"):
        d["track"] = c["track"] + 1000
    elif kind_err == "another real track" and k in ("violation", "compliant"):
        t = other_track(u, c)
        if t is None:
            return None
        d["track"] = t
    elif kind_err.startswith("time shift") and k in ("violation", "compliant"):
        s = float(kind_err.split()[2])
        key = rnd.choice(["from_s", "to_s"])
        d[key] = round(c[key] + rnd.choice([-s, s]), 2)
        if d["to_s"] < d["from_s"]:
            return None
    elif kind_err == "wrong violation type" and k == "violation":
        d["type"] = "no_vest" if c["type"] == "no_helmet" else "no_helmet"
    elif kind_err == "count value +-1" and k == "count":
        d["value"] = c["value"] + rnd.choice([-1, 1])
        if d["value"] < 0:
            d["value"] = c["value"] + 1
    elif kind_err == "count list: track missing" and k == "count" and c["tracks"]:
        d["tracks"] = c["tracks"][1:]
    elif kind_err == "count list: extra track" and k == "count":
        d["tracks"] = c["tracks"] + [max(c["tracks"] or [0]) + 1000]
    elif kind_err == "compliant over a violation" and k == "violation":
        d = {"kind": "compliant", "camera": c["camera"], "track": c["track"], "from_s": c["from_s"],
             "to_s": c["to_s"], "text": ""}
    elif kind_err == "wrong camera":
        d["camera"] = c["camera"] + "_x"
    else:
        return None
    return d


TYPES = ["unknown track", "another real track", "time shift 0.3", "time shift 1", "time shift 2", "time shift 5",
         "wrong violation type", "count value +-1", "count list: track missing", "count list: extra track",
         "compliant over a violation", "wrong camera"]
truths = {c: R.Truth(c) for c in R.clips()}
res, good = {}, [0, 0]
for u in us:
    for c in R.template_claims(u):
        good[0] += 1
        good[1] += not R.verify(c, u)[0]
for t in TYPES:
    n = caught = n_true = dropped_true = 0
    for u in us:
        for c in R.template_claims(u):
            d = corrupt(t, c, u)
            if d is None or d == c:
                continue
            ok = R.verify(d, u)[0]
            if R.judge(d, truths)[0] in ("false", "neutral"):   # neutral here = cites no annotated person
                n += 1
                caught += not ok
            else:
                n_true += 1
                dropped_true += not ok
    res[t] = {"false": n, "caught": caught, "rate": round(caught / n, 4) if n else None,
              "still_true": n_true, "still_true_dropped": dropped_true}
    print(f"{t:28s} false {caught}/{n}   still true: dropped {dropped_true}/{n_true}")
out = {"good_claims": good[0], "good_dropped": good[1], "by_error": res}
(R.ROOT / "results" / "verifier_robustness.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("good dropped", good[1], "/", good[0])
