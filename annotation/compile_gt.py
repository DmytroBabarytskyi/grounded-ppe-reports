"""Merge two annotators per clip: agreement statistics, conflicts for adjudication, ground-truth events.

Inputs : annotation/labels/<annotator>/<clip>.json (two annotators per clip),
         optional annotation/adjudication/<clip>.json with decisions on conflicts:
           {"samples": {"<tid>|<t>": {"helmet": "...", "vest": "..."}},
            "is_person": {"<tid>": true}, "same_person": [[3, 9]],
            "relabel": {"<tid>|<t>": {"vest": "yes"}}}   # re-decisions after a guide rule change
Outputs: annotation/adjudication/<clip>_todo.json (open conflicts),
         data/gt/<clip>.json (persons, violation events, ignore intervals),
         annotation/agreement.json (Cohen's kappa etc. over all clips).

Rule for a sample: same label -> keep; one 'unclear' -> 'unclear'; yes vs no -> conflict, 'unclear' until
adjudicated. Ground-truth events are maximal runs of 'no' for one person, bridging gaps <= MAX_GAP_S that
contain only 'unclear' or no sample; a 'yes' ends the run. 'unclear' stretches become ignore intervals.
Usage: python annotation/compile_gt.py
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from common import ADJ_DIR, CELLS_PER_SHEET, GT_DIR, LABELS_DIR, MAX_GAP_S, SAMPLE_DT, TASKS_DIR, load_json, save_json

ATTRS = ("helmet", "vest")
CLASSES = ("yes", "no", "unclear")


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa = {c: sum(a == c for a, _ in pairs) / n for c in CLASSES}
    pb = {c: sum(b == c for _, b in pairs) / n for c in CLASSES}
    pe = sum(pa[c] * pb[c] for c in CLASSES)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else 1.0


def pairs_of(groups) -> set[frozenset]:
    return {frozenset((str(a), str(b))) for g in groups for a, b in combinations(g, 2)}


def union_find(ids, pairs):
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        a, b = tuple(p)
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)
    return sorted((sorted(g, key=int) for g in groups.values()), key=lambda g: int(g[0]))


def runs(timeline: list[tuple[float, str]], target: str):
    """Runs of `target` (bridging unclear gaps <= MAX_GAP_S) and runs of 'unclear'."""
    events, unclear = [], []
    cur = None          # [t0, t_last]
    unc = None
    for t, v in timeline:
        if v == target:
            if cur and t - cur[1] <= MAX_GAP_S + SAMPLE_DT + 1e-6:
                cur[1] = t
            else:
                if cur:
                    events.append(cur)
                cur = [t, t]
        elif v != "unclear":          # the opposite label closes the run
            if cur:
                events.append(cur)
                cur = None
        if v == "unclear":
            if unc and t - unc[1] <= SAMPLE_DT + 1e-6:
                unc[1] = t
            else:
                if unc:
                    unclear.append(unc)
                unc = [t, t]
    if cur:
        events.append(cur)
    if unc:
        unclear.append(unc)
    close = lambda r: [round(r[0], 1), round(r[1] + SAMPLE_DT, 1)]  # noqa: E731
    return [close(r) for r in events], [close(r) for r in unclear]


def compile_clip(cid: str, labs: list[dict], stats: dict) -> None:
    task = load_json(TASKS_DIR / cid / "task.json")
    adj = load_json(ADJ_DIR / f"{cid}.json") if (ADJ_DIR / f"{cid}.json").exists() else {}
    a, b = labs[:2]
    todo = {"clip": cid, "annotators": [a["annotator"], b["annotator"]], "is_person": [], "samples": [],
            "same_person": []}

    is_person = {}
    for tid in task["tracks"]:
        pa, pb = a["tracks"][tid]["is_person"], b["tracks"][tid]["is_person"]
        stats["is_person"].append((str(pa), str(pb)))
        if pa == pb:
            is_person[tid] = pa
        elif tid in adj.get("is_person", {}):
            is_person[tid] = adj["is_person"][tid]
        else:
            is_person[tid] = False
            todo["is_person"].append({"track": tid, a["annotator"]: pa, b["annotator"]: pb})

    final: dict[str, dict[str, dict[str, str]]] = {}
    for tid, info in task["tracks"].items():
        if not is_person[tid]:
            continue
        ta, tb = a["tracks"][tid], b["tracks"][tid]
        jumps = {str(x) for x in ta.get("box_jumps", []) + tb.get("box_jumps", [])}
        final[tid] = {}
        for t in info["times"]:
            sa, sb = ta.get("samples", {}).get(t), tb.get("samples", {}).get(t)
            rec = {}
            for at in ATTRS:
                va = sa[at] if sa else "unclear"
                vb = sb[at] if sb else "unclear"
                if sa and sb:
                    stats[at].append((va, vb))
                key = f"{tid}|{t}"
                if t in jumps:
                    v = "unclear"
                elif key in adj.get("relabel", {}) and at in adj["relabel"][key]:
                    v = adj["relabel"][key][at]   # re-decision after a guide rule change; beats agreement
                elif va == vb:
                    v = va
                elif "unclear" in (va, vb):
                    v = "unclear"
                elif key in adj.get("samples", {}):
                    v = adj["samples"][key][at]
                else:
                    v = "unclear"
                    todo["samples"].append({"track": tid, "t": t, "attr": at, a["annotator"]: va,
                                            b["annotator"]: vb,
                                            "sheet": info["sheets"][info["times"].index(t) // CELLS_PER_SHEET]})
                rec[at] = v
            final[tid][t] = rec

    ga, gb = pairs_of(a["same_person"]), pairs_of(b["same_person"])
    stats["same_person"].append((len(ga & gb), len(ga | gb)))
    merge = ga & gb
    if "same_person" in adj:
        merge |= pairs_of(adj["same_person"])
    else:
        todo["same_person"] = [sorted(p, key=int) for p in (ga ^ gb)]
    persons = union_find(list(final), merge)

    gt = {"clip": cid, "persons": [], "events": [], "ignore": [],
          "missed_people": {lab["annotator"]: lab["missed_people"] for lab in labs},
          "open_conflicts": len(todo["samples"]) + len(todo["is_person"]) + len(todo["same_person"])}
    for pid, group in enumerate(persons, 1):
        for at, ev_type in (("helmet", "no_helmet"), ("vest", "no_vest")):
            tl = sorted((float(t), final[tid][t][at]) for tid in group for t in final[tid])
            ev, unc = runs(tl, "no")
            gt["events"] += [{"person": pid, "type": ev_type, "t0": e[0], "t1": e[1]} for e in ev]
            gt["ignore"] += [{"person": pid, "attr": at, "t0": u[0], "t1": u[1]} for u in unc]
        spans = [task["tracks"][tid]["span"] for tid in group]
        gt["persons"].append({"person": pid, "tracks": [int(t) for t in group],
                              "span": [min(s[0] for s in spans), round(max(s[1] for s in spans) + SAMPLE_DT, 1)]})
    save_json(gt, GT_DIR / f"{cid}.json")
    if gt["open_conflicts"]:
        save_json(todo, ADJ_DIR / f"{cid}_todo.json")
    elif (ADJ_DIR / f"{cid}_todo.json").exists():
        (ADJ_DIR / f"{cid}_todo.json").unlink()
    print(f"{cid}: {len(persons)} persons, {len(gt['events'])} events, {gt['open_conflicts']} open conflicts")


def main() -> None:
    by_clip = defaultdict(list)
    for d in sorted(p for p in LABELS_DIR.iterdir() if p.is_dir()) if LABELS_DIR.exists() else []:
        for f in sorted(d.glob("*.json")):
            by_clip[f.stem].append(load_json(f))
    stats = {"helmet": [], "vest": [], "is_person": [], "same_person": []}
    for cid, labs in sorted(by_clip.items()):
        if len(labs) < 2:
            print(f"{cid}: only {len(labs)} annotator(s), skipped")
            continue
        compile_clip(cid, labs, stats)
    agree = {}
    for at in ("helmet", "vest"):
        p = stats[at]
        definite = [(x, y) for x, y in p if "unclear" not in (x, y)]
        agree[at] = {"n": len(p), "raw_agreement": round(sum(x == y for x, y in p) / len(p), 4) if p else None,
                     "kappa_3class": kappa(p), "n_both_definite": len(definite),
                     "yes_vs_no_conflicts": sum(x != y for x, y in definite),
                     "kappa_definite": kappa(definite)}
    agree["is_person_disagreements"] = sum(x != y for x, y in stats["is_person"])
    inter = sum(i for i, _ in stats["same_person"])
    uni = sum(u for _, u in stats["same_person"])
    agree["same_person_pairs"] = {"agreed": inter, "proposed_by_either": uni}
    save_json(agree, LABELS_DIR.parent / "agreement.json")
    print(agree)


if __name__ == "__main__":
    main()
