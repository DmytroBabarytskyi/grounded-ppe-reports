"""Effect of identity switches (track fragmentation) on alarms (README E2), at the cross-validated parameters.

The pipeline's person tracks are the RF-DETR-L + ByteTrack tracks; annotators merged the tracks that belong to one
person, so data/gt/<clip>.json lists the tracks of every person. For every ground-truth incident hit by at least one
alarm we count the true alarms and the tracks they came from:
  duplicate alarms = true alarms beyond the first per incident, split into
    same-track re-alarms (the run was broken by a 'yes' or a gap longer than 1 s and confirmed again) and
    other-track alarms (the same person under another track id: an identity switch).
Also tested: a per-track cooldown (no new alarm of the same type on the same track within C seconds of the last one),
which a deployment can apply, unlike person-level merging, which needs the ground truth.
Output: results/idswitch.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

DIRS, TAU, WIN, N = ["rfdetr_m_hh", "rfdetr_m_vest"], 0.3, 2.0, 1


def run(cooldown=0.0):
    out = {t: defaultdict(int) for t in ev.TYPES}
    frag = {"persons": 0, "with_several_tracks": 0, "tracks": 0}
    for f in sorted(ev.GT.glob("*.json")):
        c = f.stem
        gt = ev.load_json(f)
        st, fps, dur = ev.states(c, DIRS, TAU)
        st = ev.smooth(st, WIN)
        tr2p = {str(t): p["person"] for p in gt["persons"] for t in p["tracks"]}
        if cooldown == 0:
            frag["persons"] += len(gt["persons"])
            frag["tracks"] += sum(len(p["tracks"]) for p in gt["persons"])
            frag["with_several_tracks"] += sum(len(p["tracks"]) > 1 for p in gt["persons"])
        for typ, attr in ev.TYPES.items():
            inc, ign = ev.gt_incidents(gt, typ)
            hits = defaultdict(list)                      # (person, k) -> [(track, alarm_t)]
            for tid, seq in st.items():
                last = -1e9
                for t0, t1, ta in ev.events(seq, 0 if attr == "helmet" else 1, N, ev.GAP_S):
                    if ta - last < cooldown:
                        out[typ]["suppressed"] += 1
                        continue
                    last = ta
                    p = tr2p.get(tid)
                    if p is None:
                        continue
                    m = [k for k, (a, b) in enumerate(inc[p]) if t0 <= b + 0.25 and t1 >= a - 0.25]
                    for k in m:
                        hits[(p, k)].append((tid, ta))
            for key, al in hits.items():
                out[typ]["incidents_hit"] += 1
                out[typ]["true_alarms"] += len(al)
                al.sort(key=lambda x: x[1])
                first = al[0][0]
                for tid, _ in al[1:]:
                    out[typ]["dup_same_track" if tid == first else "dup_other_track"] += 1
                out[typ]["incidents_with_several_tracks"] += len({t for t, _ in al}) > 1
    return frag, {t: dict(v) for t, v in out.items()}


frag, base = run()
res = {"params": {"tau": TAU, "smooth_s": WIN, "n_s": N}, "fragmentation": frag, "alarms": base, "cooldown": {}}
for cd in (10.0, 30.0, 60.0):
    res["cooldown"][str(cd)] = run(cd)[1]
(ev.ROOT / "results" / "idswitch.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
