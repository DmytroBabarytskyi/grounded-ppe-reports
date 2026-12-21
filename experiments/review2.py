"""Cheap CPU analyses requested in the second review round. Output: results/review2.json

1. cooldown: frame-level alarms (N=0) with a per-track cooldown, against temporal confirmation N (RF-DETR-M, tau 0.3,
   w 2 s, all 36 clips) -- is confirmation better than simply rate-limiting alarms?
2. mcnemar: incident-level paired comparison of RF-DETR-M and YOLO11s, each at its own cross-validated parameters
   (test folds pooled), per type and pooled.
3. Poisson 95% intervals of the benchmark false-alarm rates at the selected points (Table e2).
4. reports: dropped-but-true claims by kind and verifier reason (E3 GT log, E4 detected log); person-agnostic scores of
   the two-sided report (for the VLM table); count claims judged by value only; sentence-field consistency of kept
   claims (numbers and equipment words in the sentence against the claim's fields).
"""
import json
import re
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402
import reports as rp  # noqa: E402
from scipy.stats import chi2  # noqa: E402

OUT = {}
R4 = sys.argv[1:]          # round 4: only the report analyses (section 4) for these sources
CLIPS = sorted(p.stem for p in ev.GT.glob("*.json"))
RF, YO = ["rfdetr_m_hh", "rfdetr_m_vest"], ["yolo11s_hh", "yolo11s_vest"]


def per_clip(dirs, tau, win):
    out = {}
    for c in CLIPS:
        st, fps, dur = ev.states(c, dirs, tau)
        out[c] = (ev.smooth(st, win), ev.load_json(ev.GT / f"{c}.json"), ev.non_person_tracks(c), dur)
    return out


def alarms(data, typ, n, gap, cooldown=0.0, clips=None):
    """-> (set of hit incidents (clip, person, k), n incidents, false alarms, hours)."""
    ai = 0 if ev.TYPES[typ] == "helmet" else 1
    hit, n_inc, fa, hours = set(), 0, 0, 0.0
    for c in clips or CLIPS:
        st, gt, nonp, dur = data[c]
        hours += dur / 3600
        inc, ign = ev.gt_incidents(gt, typ)
        n_inc += sum(len(v) for v in inc.values())
        tr2p = {str(t): p["person"] for p in gt["persons"] for t in p["tracks"]}
        for tid, seq in st.items():
            last = -1e9
            for t0, t1, ta in ev.events(seq, ai, n, gap):
                if ta - last < cooldown:
                    continue
                last = ta
                p = tr2p.get(tid)
                if p is None:
                    fa += tid in nonp
                    continue
                m = [k for k, (a, b) in enumerate(inc[p]) if t0 <= b + 0.25 and t1 >= a - 0.25]
                if m:
                    hit.update((c, p, k) for k in m)
                elif not all(any(a - 0.25 <= x <= b + 0.25 for a, b in ign[p]) for x in (t0, t1)):
                    fa += 1
    return hit, n_inc, fa, hours


def poisson_ci(k, hours):
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return round(lo / hours, 1), round(hi / hours, 1)


if not R4:
    # 1. cooldown against confirmation
    rf = per_clip(RF, 0.3, 2.0)
    cd = {}
    for typ in ev.TYPES:
        rows = {}
        for n, c in [(0, 0), (0, 10), (0, 30), (0, 60), (0.5, 0), (1, 0), (1, 30)]:
            hit, ninc, fa, h = alarms(rf, typ, n, 0.0 if n == 0 else ev.GAP_S, c)
            rows[f"N{n}_cd{c}"] = {"recall": round(len(hit) / ninc, 3), "fa": fa, "fa_per_hour": round(fa / h, 1)}
        cd[typ] = rows
    OUT["cooldown"] = cd

    # 2. McNemar, each model at its own cross-validated parameters (pooled test folds)
    def cv_hits(dirs, name):
        cv = ev.load_json(ev.ROOT / "results" / f"e2cv_{name}.json")
        A, B = cv["folds"]
        hits = {t: set() for t in ev.TYPES}
        params = []
        for run, test in zip(cv["runs"], (B, A)):
            d = per_clip(dirs, run["tau"], run["smooth_s"])
            params.append((run["tau"], run["smooth_s"], run["n_s"]))
            for typ in ev.TYPES:
                hits[typ] |= alarms(d, typ, run["n_s"], ev.GAP_S, clips=test)[0]
        return hits, params


    def exact_p(b, c):
        n, k = b + c, min(b, c)
        return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


    hr, pr = cv_hits(RF, "rfdetr_m_hh+rfdetr_m_vest")
    hy, py = cv_hits(YO, "yolo11s_hh+yolo11s_vest")
    mc = {"params_rf": pr, "params_yolo": py}
    B = C = 0
    for typ in ev.TYPES:
        b, c = len(hr[typ] - hy[typ]), len(hy[typ] - hr[typ])
        B, C = B + b, C + c
        mc[typ] = {"rf": len(hr[typ]), "yolo": len(hy[typ]), "rf_only": b, "yolo_only": c, "p": round(exact_p(b, c), 4)}
    mc["pooled"] = {"rf_only": B, "yolo_only": C, "p": round(exact_p(B, C), 4)}
    OUT["mcnemar_cv"] = mc

    # 3. Poisson intervals at the selected points of Table e2 (pooled CV test folds)
    pois = {}
    for name in ("rfdetr_m_hh+rfdetr_m_vest", "yolo11s_hh+yolo11s_vest"):
        cv = ev.load_json(ev.ROOT / "results" / f"e2cv_{name}.json")
        for typ in ev.TYPES:
            fa = sum(r["test"][typ]["false_alarms"] for r in cv["runs"])
            h = sum(r["test"][typ]["false_alarms"] / r["test"][typ]["fa_per_hour"] for r in cv["runs"]
                    if r["test"][typ]["fa_per_hour"])
            h = h or None
            pois[f"{name}/{typ}"] = {"fa": fa, "ci": poisson_ci(fa, sum(rf[c][3] for c in CLIPS) / 3600)}
    OUT["poisson_selected"] = pois
    OUT["benchmark_seconds"] = round(sum(rf[c][3] for c in CLIPS), 1)

# 4. reports
NUM = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def sentence_issue(c):
    """Return a reason if the sentence contradicts the claim's fields, else None."""
    t = (c.get("text") or "").lower()
    k = c.get("kind")
    if k == "count":
        nums = [int(x) for x in re.findall(r"\b\d+\b", t)] + [NUM[w] for w in re.findall(r"\b[a-z]+\b", t) if w in NUM]
        if t.startswith("no ") or " no one" in t or "nobody" in t:
            nums.append(0)
        v = rp._int(c.get("value"))
        if nums and v is not None and v not in nums:
            return "count number"
        typ = c.get("type")
        if typ == "no_helmet" and "vest" in t and "helmet" not in t and "hat" not in t:
            return "count type"
        if typ == "no_vest" and ("helmet" in t or "hat" in t) and "vest" not in t:
            return "count type"
        return None
    times = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", t)]
    a, b = rp._num(c.get("from_s")), rp._num(c.get("to_s"))
    tr = rp._int(c.get("track"))
    cand = [x for x in times if x != tr]
    if a is not None and b is not None and any(min(abs(x - a), abs(x - b)) > rp.TOL_S for x in cand if x > 0.0):
        if not any(abs(x - a) <= rp.TOL_S for x in cand) or not any(abs(x - b) <= rp.TOL_S for x in cand):
            return "time"
    if k == "violation":
        typ = c.get("type")
        if typ == "no_helmet" and "vest" in t and "helmet" not in t and "hat" not in t:
            return "violation type"
        if typ == "no_vest" and ("helmet" in t or "hat" in t) and "vest" not in t:
            return "violation type"
    if k == "compliant" and (("vest" in t) != ("helmet" in t or "hat" in t) or "without" in t or " no " in f" {t} "):
        return "compliant: one item or negation"
    return None


def load_outputs(source):
    d = rp.REP / source
    inp = ev.load_json(d / "inputs.json")
    units = {u["id"]: u for u in rp.add_protected(inp["units"], inp["meta"])}
    outs = defaultdict(dict)
    for line in (d / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        outs[r["sample"]][r["id"]] = r["text"]
    return units, outs


truths = {c: rp.Truth(c) for c in CLIPS}
rep = {}
for source in (R4 or ("gt", "rfdetr_m_hh+rfdetr_m_vest")):
    units, outs = load_outputs(source)
    dropped_true = defaultdict(int)
    agn, cnt_val, sent = [], defaultdict(lambda: [0, 0]), defaultdict(int)
    n_kept = 0
    for s, texts in sorted(outs.items()):
        ver = {}
        for uid, txt in texts.items():
            cl, _ = rp.parse(txt)
            kept = []
            for c in cl:
                good, why = rp.verify(c, units[uid])
                if good:
                    kept.append(c)
                    n_kept += 1
                    iss = sentence_issue(c)
                    if iss:
                        sent[iss] += 1
                elif rp.judge(c, truths)[0] == "true":
                    dropped_true[f"{c.get('kind')}/{why}"] += 1
            ver[uid] = kept
        two = {u: rp.complete(v, units[u]) for u, v in ver.items()}
        agn.append(rp.metrics({u: v for u, v in two.items() if u.startswith("cam")}, units, truths, agnostic=True))
        for name, per in (("two_sided", two),):
            for u, cl in per.items():
                for c in cl:
                    if c.get("kind") == "count" and c.get("type") in rp.TYPES + ("persons",):
                        v = rp._int(c.get("value"))
                        cnt_val[name][0] += truths[c["camera"]].count_any(c["type"], v) == "true"
                        cnt_val[name][1] += 1
    tmpl = {u: rp.template_claims(x) for u, x in units.items()}
    tc = [0, 0]
    for u, cl in tmpl.items():
        for c in cl:
            if c["kind"] == "count":
                tc[0] += truths[c["camera"]].count_any(c["type"], c["value"]) == "true"
                tc[1] += 1
    ns = len(outs)
    rep[source] = {
        "dropped_true_per_run": {k: round(v / ns, 2) for k, v in sorted(dropped_true.items())},
        "two_sided_agnostic": {k: round(sum(m[k] for m in agn) / ns, 4) for k in ("claims", "hallucination",
                                                                                 "completeness_gt")},
        "count_value_correct": {"template": round(tc[0] / tc[1], 4),
                                "two_sided": round(cnt_val["two_sided"][0] / cnt_val["two_sided"][1], 4)},
        "sentence_issues_per_run": {k: round(v / ns, 2) for k, v in sent.items()},
        "kept_per_run": round(n_kept / ns, 1),
    }
OUT["reports"] = rep

(ev.ROOT / "results" / ("review2_r4.json" if R4 else "review2.json")).write_text(json.dumps(OUT, indent=1), encoding="utf-8")
print(json.dumps(OUT, indent=1))
