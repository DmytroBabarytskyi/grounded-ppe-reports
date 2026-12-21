"""Score the VLM baseline with 16 frames at 2 frames/s (round 5) like the 8-frame run. -> results/vlm16.json"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402
import reports as R  # noqa: E402

truths = {c: R.Truth(c) for c in R.clips()}
out = {}
for name in ("vlm", "vlm16"):
    d = R.REP / name
    vu = {u["id"]: u for u in ev.load_json(d / "inputs.json")["units"]}
    vo = defaultdict(dict)
    for line in (d / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        vo[r["sample"]][r["id"]] = r["text"]
    rows = []
    for s, texts in sorted(vo.items()):
        per, fails = {}, 0
        for uid, txt in texts.items():
            cl, ok = R.parse(txt)
            fails += not ok
            per[uid] = cl
        m = R.metrics(per, vu, truths, agnostic=True)
        m["parse_fail"] = fails / len(texts)
        rows.append(m)
    out[name] = {k: round(statistics.mean(r[k] for r in rows), 4) for k in ("claims", "hallucination",
                                                                              "completeness_gt", "parse_fail")}
    print(name, out[name])
(ev.ROOT / "results" / "vlm16.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
