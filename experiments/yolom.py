"""Round 5: YOLO11m against RF-DETR-M (and YOLO11s), paired incident-level McNemar, each detector at its own
cross-validated parameters (pooled test folds). Same procedure as review2.py section 2. Output: results/yolom.json"""
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import events as ev  # noqa: E402

CLIPS = sorted(p.stem for p in ev.GT.glob("*.json"))
DET = {"rf": ["rfdetr_m_hh", "rfdetr_m_vest"], "y11s": ["yolo11s_hh", "yolo11s_vest"], "y11m": ["yolo11m_hh", "yolo11m_vest"]}


def per_clip(dirs, tau, win):
    out = {}
    for c in CLIPS:
        st, fps, dur = ev.states(c, dirs, tau)
        out[c] = (ev.smooth(st, win), ev.load_json(ev.GT / f"{c}.json"), ev.non_person_tracks(c), dur)
    return out


def hits(data, typ, n, gap, clips):
    ai = 0 if ev.TYPES[typ] == "helmet" else 1
    hit = set()
    for c in clips:
        st, gt, nonp, dur = data[c]
        inc, ign = ev.gt_incidents(gt, typ)
        tr2p = {str(t): p["person"] for p in gt["persons"] for t in p["tracks"]}
        for tid, seq in st.items():
            for t0, t1, ta in ev.events(seq, ai, n, gap):
                p = tr2p.get(tid)
                if p is None:
                    continue
                hit.update((c, p, k) for k, (a, b) in enumerate(inc[p]) if t0 <= b + 0.25 and t1 >= a - 0.25)
    return hit


def cv_hits(key):
    dirs = DET[key]
    cv = ev.load_json(ev.ROOT / "results" / f"e2cv_{'+'.join(dirs)}.json")
    A, B = cv["folds"]
    h = {t: set() for t in ev.TYPES}
    for run, test in zip(cv["runs"], (B, A)):
        d = per_clip(dirs, run["tau"], run["smooth_s"])
        for typ in ev.TYPES:
            h[typ] |= hits(d, typ, run["n_s"], ev.GAP_S, test)
    return h, [(r["tau"], r["smooth_s"], r["n_s"]) for r in cv["runs"]]


def exact_p(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    H = {k: cv_hits(k) for k in DET}
    OUT = {"params": {k: v[1] for k, v in H.items()}}
    for a, b in (("rf", "y11m"), ("y11s", "y11m")):
        ha, hb = H[a][0], H[b][0]
        r, B, C = {}, 0, 0
        for typ in ev.TYPES:
            x, y = len(ha[typ] - hb[typ]), len(hb[typ] - ha[typ])
            B, C = B + x, C + y
            r[typ] = {a: len(ha[typ]), b: len(hb[typ]), f"{a}_only": x, f"{b}_only": y, "p": round(exact_p(x, y), 4)}
        r["pooled"] = {f"{a}_only": B, f"{b}_only": C, "p": round(exact_p(B, C), 4)}
        OUT[f"{a}_vs_{b}"] = r
    (ev.ROOT / "results" / "yolom.json").write_text(json.dumps(OUT, indent=1))
    print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main()
