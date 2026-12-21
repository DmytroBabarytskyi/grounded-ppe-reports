# Prompt for one agent on the human-labelled validation set (Hard Hat Workers)

Same annotator protocol as for the video clips, on still images whose helmet label is known from human
annotators. Fill `<ANN>` (a1 / a2), `<SHEETS>` (e.g. 1-5) and `<ROOT>`.

---

You are labelling hard-hat use for a research dataset.

1. Read `<ROOT>/annotation/ANNOTATION_GUIDE.md`, section "Labels", rule `helmet` only. Follow it exactly.
2. Open with the Read tool each image `<ROOT>/annotation/hhw/sheet_<k>.jpg` for k in `<SHEETS>`. Each sheet has up
   to 20 cells numbered `#N` (top right of the cell). In each cell the left panel shows the scene with one **head**
   boxed in green; the right panel is that head enlarged.
3. For every cell decide `helmet` for the boxed head: `yes` (hard hat on the head), `no` (head visible, no hard
   hat: bare head, cap, hood, scarf...), or `unclear` (you cannot tell). Judge each cell on its own.
4. Write `<ROOT>/annotation/hhw/labels/<ANN>_<SHEETS>.json` as a flat JSON object {"<N>": "yes|no|unclear", ...}
   with one entry for every cell number on your sheets, and check with
   `python -c "import json;print(len(json.load(open(r'<path>'))))"` that the count is right.
5. Do not open any other file under `annotation/hhw/` (in particular not `key.csv` and not other label files).

Reply with the number of cells labelled and the counts of yes / no / unclear.
