"""Sensitivity of the verifier to its time tolerance TOL_S (fifth review round), and false-claim rates by claim kind.
For each tolerance: claims kept per run, false claims caught, claims the GT scorer accepts that are dropped, and the
false-claim rate after verification (round 5: Qwen3-14B and Phi-4-mini reports, GT log and detected log). Output: results/tol_sensitivity_r5.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402
import reports as R  # noqa: E402

truths = {c: R.Truth(c) for c in R.clips()}
out = {}
for src in ("gt_p_q14", "rfdetr_op_p_q14", "gt_p_phi", "rfdetr_op_p_phi"):
    inp = ev.load_json(R.REP / src / "inputs.json")
    U = {u["id"]: u for u in R.add_protected(inp["units"], inp["meta"])}
    outs = defaultdict(dict)
    for line in (R.REP / src / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        outs[r["sample"]][r["id"]] = r["text"]
    ns = len(outs)
    res = {}
    for tol in (0.0, 0.1, 0.3, 0.6, 1.0, 5.0):
        R.TOL_S = tol
        a = defaultdict(float)
        for s, texts in outs.items():
            for uid, txt in texts.items():
                for c in R.parse(txt)[0]:
                    v = R.judge(c, truths)[0]
                    keep = R.verify(c, U[uid])[0]
                    a["kept"] += keep / ns
                    a["false_caught"] += (v == "false" and not keep) / ns
                    a["false_kept"] += (v == "false" and keep) / ns
                    a["true_dropped"] += (v == "true" and not keep) / ns
                    a["true_kept"] += (v == "true" and keep) / ns
        a = {k: round(x, 1) for k, x in a.items()}
        a["false_rate_kept"] = round(100 * a["false_kept"] / (a["false_kept"] + a["true_kept"]), 2)
        res[str(tol)] = a
    R.TOL_S = 0.6
    # false-claim rate by kind: unverified LLM and two-sided report
    kinds = {m: defaultdict(lambda: [0.0, 0.0]) for m in ("llm", "two_sided", "template")}
    for u in U.values():
        for c in R.template_claims(u):
            v = R.judge(c, truths)[0]
            if v != "neutral":
                kinds["template"][c["kind"]][0] += v == "false"
                kinds["template"][c["kind"]][1] += 1
    for s, texts in outs.items():
        for uid, txt in texts.items():
            cl = R.parse(txt)[0]
            kept = [c for c in cl if R.verify(c, U[uid])[0]]
            for m, cs in (("llm", cl), ("two_sided", R.complete(kept, U[uid]))):
                for c in cs:
                    v = R.judge(c, truths)[0]
                    if v != "neutral" and c.get("kind") in ("violation", "compliant", "count"):
                        kinds[m][c["kind"]][0] += (v == "false") / ns
                        kinds[m][c["kind"]][1] += 1 / ns
    out[src] = {"tol": res, "by_kind": {m: {k: {"false": round(f, 1), "n": round(n, 1),
                                                 "rate": round(100 * f / n, 1) if n else None}
                                             for k, (f, n) in d.items()} for m, d in kinds.items()}}
    print(src, json.dumps(out[src], indent=None))
(ev.ROOT / "results" / "tol_sensitivity_r5.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
