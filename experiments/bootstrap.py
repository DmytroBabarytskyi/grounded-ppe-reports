"""Clip-level bootstrap of the report false-claim rates (E3/E4). Output: results/bootstrap.json

Resampling unit: a group of three clips with its three camera reports and its shift report (12 groups), so claims of
one clip never fall on both sides of a resample. Rates are pooled over the three LLM samples.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402
import reports as rp  # noqa: E402

B = 5000
truths = {c: rp.Truth(c) for c in rp.clips()}
OUT = {}
SOURCES = sys.argv[1:] or ["gt", "rfdetr_m_hh+rfdetr_m_vest"]
OUTF = "bootstrap.json" if not sys.argv[1:] else "bootstrap_r4.json"
for source in SOURCES:
    d = rp.REP / source
    inp = ev.load_json(d / "inputs.json")
    units = {u["id"]: u for u in rp.add_protected(inp["units"], inp["meta"])}
    group = {}
    for u in units.values():
        if u["id"].startswith("shift"):
            for cam in u["cameras"]:
                group[f"cam_{cam['camera']}"] = u["id"]
            group[u["id"]] = u["id"]
    outs = defaultdict(dict)
    for line in (d / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        outs[r["sample"]][r["id"]] = r["text"]
    cnt = defaultdict(lambda: defaultdict(lambda: [0, 0]))     # method -> group -> [false, true+false]

    def add(method, uid, claims, scale=1.0):
        for c in claims:
            v = rp.judge(c, truths)[0]
            if v == "neutral":
                continue
            cnt[method][group[uid]][0] += scale * (v == "false")
            cnt[method][group[uid]][1] += scale

    ns = len(outs)
    for uid, u in units.items():
        add("template", uid, rp.template_claims(u), 1.0)
    for s, texts in outs.items():
        for uid, txt in texts.items():
            cl, _ = rp.parse(txt)
            kept = [c for c in cl if rp.verify(c, units[uid])[0]]
            add("llm", uid, cl, 1 / ns)
            add("two_sided", uid, rp.complete(kept, units[uid]), 1 / ns)
    groups = sorted({g for g in group.values()})
    rnd = random.Random(0)

    def rate(m, gs):
        f = sum(cnt[m][g][0] for g in gs)
        n = sum(cnt[m][g][1] for g in gs)
        return 100 * f / n if n else 0.0

    res = {m: round(rate(m, groups), 2) for m in ("template", "llm", "two_sided")}
    diffs = {"two_sided-template": [], "llm-two_sided": []}
    for _ in range(B):
        gs = [rnd.choice(groups) for _ in groups]
        diffs["two_sided-template"].append(rate("two_sided", gs) - rate("template", gs))
        diffs["llm-two_sided"].append(rate("llm", gs) - rate("two_sided", gs))
    for k, v in diffs.items():
        v.sort()
        res[k] = {"diff": round(rate(k.split("-")[0], groups) - rate(k.split("-")[1], groups), 2),
                  "ci95": [round(v[int(0.025 * B)], 2), round(v[int(0.975 * B)], 2)]}
    OUT[source] = res
(ev.ROOT / "results" / OUTF).write_text(json.dumps(OUT, indent=1), encoding="utf-8")
print(json.dumps(OUT, indent=1))
