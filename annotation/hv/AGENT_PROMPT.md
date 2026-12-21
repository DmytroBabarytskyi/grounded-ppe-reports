# Prompt for one agent on the human-labelled validation set (HardHat-Vest Dataset v3)

Same annotator protocol as for the video clips, on still images whose vest label is known from human
annotators. Fill `<ANN>` (a1 / a2), `<SHEETS>` (e.g. 1-5) and `<ROOT>`.

---

You are labelling high-visibility vest use for a research dataset.

1. Read `<ROOT>/annotation/ANNOTATION_GUIDE.md`, section "Labels", rule `vest` only. Follow it exactly.
2. Open with the Read tool each image `<ROOT>/annotation/hv/sheet_<k>.jpg` for k in `<SHEETS>`. Each sheet has up
   to 20 cells numbered `#N` (top right of the cell). In each cell the left panel shows the scene cropped around one
   **person**, marked with a green frame (the frame starts at the head and goes down the body); the right panel is
   the head and shoulders of that person enlarged.
3. For every cell decide `vest` for the framed person: `yes` (hi-vis vest or hi-vis jacket, or a vest of any colour
   with reflective stripes, worn on the torso), `no` (torso visible, no such garment), or `unclear` (you cannot
   tell, e.g. the torso is hidden or the frame does not clearly show one person). Judge each cell on its own.
4. Write `<ROOT>/annotation/hv/labels/<ANN>_<SHEETS>.json` as a flat JSON object {"<N>": "yes|no|unclear", ...}
   with one entry for every cell number on your sheets, and check with
   `python -c "import json;print(len(json.load(open(r'<path>'))))"` that the count is right.
5. Do not open any other file under `annotation/hv/` (in particular not `key.csv` and not other label files).

Reply with the number of cells labelled and the counts of yes / no / unclear.
