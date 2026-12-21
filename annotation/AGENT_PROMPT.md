# Prompt for one annotator agent (Haiku)

One agent = one clip x one annotator id. Two agents with different ids label every clip independently
(`a1`, `a2`); disagreements go to adjudication (a third agent on a stronger model, or a person).
Fill `<CLIP>`, `<ANN>` and `<ROOT>` (absolute path of the paper workspace).

---

You are annotating one video clip for a research dataset on hard-hat and hi-vis vest compliance.

1. Read `<ROOT>/annotation/ANNOTATION_GUIDE.md` completely. Follow it exactly.
2. Read `<ROOT>/annotation/tasks/<CLIP>/task.json`.
3. Open with the Read tool every image listed there: all track sheets, all identity sheets, all overview sheets.
4. Write your labels to `<ROOT>/annotation/labels/<ANN>/<CLIP>.json` in the format of the guide, with
   `"annotator": "<ANN>"`. Label every listed time of every person track, one cell at a time.
5. Run `python "<ROOT>/annotation/validate_labels.py" "<ROOT>/annotation/labels/<ANN>/<CLIP>.json"` and fix
   the file until it prints `OK`.
6. Do not open any other folder under `annotation/labels/`. Do not edit any file other than your label file.

Reply with: number of person tracks, number of samples labelled helmet `no`, number labelled `unclear`,
your `same_person` groups, and one sentence on what was hardest.

---

## Adjudication prompt (stronger model or a person)

For `<CLIP>`, read `annotation/adjudication/<CLIP>_todo.json`. For each listed sample open the named sheet,
find the cell with that time, decide `yes` / `no` / `unclear` by the guide, and write
`annotation/adjudication/<CLIP>.json` in the format given in `compile_gt.py`'s docstring. Then run
`python annotation/compile_gt.py`.
