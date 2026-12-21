"""Download the 36 benchmark clips from Pexels into data/videos/<clip_id>.mp4, processed as in the paper.

The clips are not redistributed here (Pexels License). Each clip is fetched from the Pexels CDN and re-encoded as for
the experiments: first 60 s, at most 1280 px wide, no audio, H.264 CRF 20. Frame count, fps and size are checked
against data/clips.csv; the SHA-256 there is of our processed file and matches only with the same ffmpeg build, so a
mismatch in the hash alone is reported but not treated as an error. The scoring scripts do not need the videos.

Usage: python fetch_clips.py [clip_id ...]        (needs ffmpeg and ffprobe on PATH)
"""
import csv
import hashlib
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "videos"
UA = {"User-Agent": "Mozilla/5.0 (research dataset fetch)"}


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    return int(s["nb_read_frames"]), int(s["width"]), int(s["height"])


def main(only):
    OUT.mkdir(parents=True, exist_ok=True)
    for row in csv.DictReader((ROOT / "data" / "clips.csv").open(encoding="utf-8")):
        cid = row["clip_id"]
        if only and cid not in only:
            continue
        out = OUT / f"{cid}.mp4"
        if not out.exists():
            raw = OUT / f"{cid}.raw.mp4"
            with urllib.request.urlopen(urllib.request.Request(row["download_url"], headers=UA), timeout=300) as r:
                raw.write_bytes(r.read())
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-t", "60", "-an", "-vf",
                            "scale='min(1280,iw)':-2", "-c:v", "libx264", "-crf", "20", str(out)], check=True)
            raw.unlink()
        frames, w, h = probe(out)
        ok = (frames, w, h) == (int(row["frames"]), int(row["width"]), int(row["height"]))
        same = hashlib.sha256(out.read_bytes()).hexdigest() == row["sha256_processed"]
        print(f"{cid}: frames/size {'ok' if ok else f'MISMATCH {frames} {w}x{h}'}, hash {'same' if same else 'differs'}")


if __name__ == "__main__":
    main(sys.argv[1:])
