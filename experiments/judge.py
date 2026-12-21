"""LLM-judge baseline for the verifier (fourth review round): a language model sees the same event log as the verifier
and a numbered list of claims and says which ones the log supports. Compared with the code verifier on
  inject  the template claims of the 36 ground-truth camera logs, each followed by one corrupted copy (one error type
          per claim, chosen at random from the types of experiments/verifier_robustness.py);
  e3, e4  the claims Qwen3-4B wrote from the ground-truth and the detected logs (sample 0, camera reports).
Every claim carries its ground-truth label (reports.judge) and the verifier's decision, so both checkers are scored
on the same claims: false claims caught, true claims wrongly dropped.

Usage:
  python experiments/judge.py prepare      -> data/reports/judge/inputs.json  (then kaggle/build_reports.py judge)
  python experiments/judge.py score        (reads data/reports/judge/outputs.jsonl) -> results/judge.json
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reports as R  # noqa: E402
import verifier_robustness as VR  # noqa: E402  (runs its own analysis on import; cheap)

DIR = R.REP / "judge"
CHUNK = 8                 # claims per judge prompt (long prompts ran out of T4 memory)
SYSTEM = """You check an incident report written from an event log of a video analytics system. The log is the only
source of truth. For every numbered claim decide whether the log supports it exactly:
  violation: the log has a violation of that camera, track and type with the same start and end time (rounding to
             0.5 s is fine);
  compliant: the track was seen with both a helmet and a vest for the whole claimed interval, i.e. the interval lies
             inside one of that track's "protected" intervals;
  count: the listed tracks are exactly the tracks of that camera with that violation type (all tracks for "persons"),
         and the value equals the number of listed tracks.
Answer with one JSON object and nothing else: {"verdicts": [{"i": <claim number>, "supported": true|false}, ...]},
one verdict per claim."""


def unit_msgs(cams, claims):
    log = {"cameras": cams}
    lines = "\n".join(f"{i}. " + json.dumps({k: v for k, v in c.items() if k not in ("added",)}) for i, c in
                      enumerate(claims))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Event log:\n" + json.dumps(log) + "\n\nClaims:\n" + lines}]


def labelled(claims, unit, truths, neutral_is_false=False):
    out = []
    for c in claims:
        t = R.judge(c, truths)[0]
        if neutral_is_false and t == "neutral":      # injection set: cites no annotated person (as in Table rob)
            t = "false"
        out.append({"claim": c, "truth": t, "verifier": bool(R.verify(c, unit)[0])})
    return out


def add_units(units, uid, name, cams, lab):
    for k in range(0, len(lab), CHUNK):
        part = lab[k:k + CHUNK]
        units.append({"id": f"{uid}_{k // CHUNK}", "set": name, "labels": part,
                      "messages": unit_msgs(cams, [x["claim"] for x in part])})


def prepare():
    rnd = random.Random(1)
    truths = {c: R.Truth(c) for c in R.clips()}
    units = []
    gt_units = [u for u in R.add_protected(R.units([R.log_from_gt(c) for c in R.clips()]), {"source": "gt"})
                if u["id"].startswith("cam")]
    for u in gt_units:
        cl = []
        for c in R.template_claims(u):
            cl.append(c)
            for t in rnd.sample(VR.TYPES, len(VR.TYPES)):
                d = VR.corrupt(t, c, u)
                if d is not None and d != c:
                    cl.append({**d, "_err": t})
                    break
        rnd.shuffle(cl)
        lab = labelled([{k: v for k, v in c.items() if k != "_err"} for c in cl], u, truths, True)
        for x, c in zip(lab, cl):
            x["err"] = c.get("_err")
        add_units(units, f"inject_{u['id']}", "inject", u["cameras"], lab)
    for name, src in (("e3", "gt_p"), ("e4", "rfdetr_op_p")):
        inp = R.ev.load_json(R.REP / src / "inputs.json")
        ub = {u["id"]: u for u in R.add_protected(inp["units"], inp["meta"])}
        for line in (R.REP / src / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["sample"] != 0 or not r["id"].startswith("cam"):
                continue
            cl, _ = R.parse(r["text"])
            if not cl:
                continue
            lab = labelled(cl, ub[r["id"]], truths)
            add_units(units, f"{name}_{r['id']}", name, ub[r["id"]]["cameras"], lab)
    DIR.mkdir(parents=True, exist_ok=True)
    meta = {"source": "judge", "note": "ids do not start with cam/shift: max_new_tokens 2048"}
    (DIR / "inputs.json").write_text(json.dumps({"meta": meta, "units": units}, indent=1), encoding="utf-8")
    n = defaultdict(int)
    for u in units:
        n[u["set"]] += len(u["labels"])
    print(len(units), "units;", dict(n), "claims")


def verdicts(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return {int(v["i"]): bool(v["supported"]) for v in json.loads(m.group(0))["verdicts"]}
    except Exception:  # noqa: BLE001
        return {}


def score():
    units = {u["id"]: u for u in R.ev.load_json(DIR / "inputs.json")["units"]}
    res = defaultdict(lambda: defaultdict(int))
    tag = sys.argv[2] if len(sys.argv) > 2 else ""          # e.g. _q14: outputs of a second judge (round 5)
    for line in (DIR.parent / f"judge{tag}" / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        u = units[r["id"]]
        v = verdicts(r["text"])
        for i, x in enumerate(u["labels"]):
            if x["truth"] == "neutral":
                continue
            s = res[f"{u['set']}_s{r['sample']}"]
            judge_keep = v.get(i, True)               # a missing verdict keeps the claim
            for who, keep in (("judge", judge_keep), ("verifier", x["verifier"])):
                if x["truth"] == "false":
                    s[f"{who}_false_caught"] += not keep
                else:
                    s[f"{who}_true_dropped"] += not keep
                    if u["set"] == "inject":          # round 6: uncorrupted template claims vs corrupted-but-true
                        s[f"{who}_true_dropped_{'clean' if x.get('err') is None else 'corrupted'}"] += not keep
            s["false"] += x["truth"] == "false"
            s["true"] += x["truth"] == "true"
            if u["set"] == "inject" and x["truth"] == "true":
                s["true_clean" if x.get("err") is None else "true_corrupted"] += 1
            s["missing_verdict"] += i not in v
    out = {k: dict(v) for k, v in res.items()}
    (R.ROOT / "results" / f"judge{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()
