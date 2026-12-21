"""Round 6: clip-level tests of the detector ranking. Incidents of one clip are correlated, so on top of the
incident-level McNemar test we (1) run an exact sign-flip permutation test on the per-clip differences in detected
incidents (each detector at its own cross-validated parameters, pooled test folds) and (2) a clip bootstrap of the
recall difference. Output: results/clip_test.json"""
import json
import random
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402
from yolom import CLIPS, DET, cv_hits  # noqa: E402


def n_inc():
    out = {}
    for c in CLIPS:
        g = ev.load_json(ev.GT / f"{c}.json")
        out[c] = {t: sum(len(v) for v in ev.gt_incidents(g, t)[0].values()) for t in ev.TYPES}
    return out


def test(ha, hb, ninc, types, B=20000, seed=0):
    d = {c: sum(sum(1 for x in ha[t] if x[0] == c) - sum(1 for x in hb[t] if x[0] == c) for t in types) for c in CLIPS}
    nz = [v for v in d.values() if v]
    obs = sum(nz)
    # exact sign-flip distribution over clips with a non-zero difference
    cnt = tot = 0
    for signs in product((1, -1), repeat=len(nz)):
        tot += 1
        cnt += abs(sum(s * v for s, v in zip(signs, nz))) >= abs(obs)
    N = sum(ninc[c][t] for c in CLIPS for t in types)
    rnd = random.Random(seed)
    boots = []
    for _ in range(B):
        cs = [rnd.choice(CLIPS) for _ in CLIPS]
        n = sum(ninc[c][t] for c in cs for t in types)
        boots.append(sum(d[c] for c in cs) / n if n else 0.0)
    boots.sort()
    return {"diff_incidents": obs, "recall_diff": round(obs / N, 4), "clips_differing": len(nz),
            "clips_a_better": sum(v > 0 for v in nz), "clips_b_better": sum(v < 0 for v in nz),
            "perm_p": round(cnt / tot, 4),
            "boot_ci95": [round(boots[int(0.025 * B)], 4), round(boots[int(0.975 * B)], 4)]}


H = {k: cv_hits(k)[0] for k in DET}
ninc = n_inc()
OUT = {}
for a, b in (("rf", "y11s"), ("rf", "y11m"), ("y11m", "y11s")):
    OUT[f"{a}_vs_{b}"] = {name: test(H[a], H[b], ninc, ts) for name, ts in
                          (("pooled", list(ev.TYPES)),) + tuple((t, [t]) for t in ev.TYPES)}
(ev.ROOT / "results" / "clip_test.json").write_text(json.dumps(OUT, indent=1))
print(json.dumps(OUT, indent=1))
