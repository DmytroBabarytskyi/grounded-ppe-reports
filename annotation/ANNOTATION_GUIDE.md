# Annotation guide: PPE state of tracked people in video clips

You label **one clip**. A detector and tracker have already found people and given each a track number
(`T7`). You do not draw boxes. You answer, from images, three things:

1. For each track, at each sampled moment: is the person wearing a **hard hat** and a **high-visibility vest**?
2. Which tracks are the **same person** (the tracker sometimes gives one person two numbers).
3. Which **people the tracker missed**, and which tracks are **not people**.

Your work is the ground truth for a research paper. Accuracy matters more than speed. When you cannot see,
say `unclear`. Never guess.

## Files you get

All in `annotation/tasks/<clip>/`:

| File | What it shows |
|---|---|
| `task.json` | list of tracks, their sheets and the exact sample times you must label |
| `track_T<id>_p<k>.jpg` | one sheet per track (more for long tracks): cells in time order. Each cell has the full-body crop (left, the person of this track inside a thin green frame) and an enlarged view of the head and shoulders (right), with the time `t=12.5` printed on top |
| `identity_p<k>.jpg` | one row per track: crops at its start, middle and end, with its time span |
| `overview_p<k>.jpg` | whole frames every 2 s with all track boxes and numbers drawn |

Open every image with the Read tool. Look at the zoomed head panel for the hat and at the body crop for the vest.

## Labels

`helmet`:
- `yes`: a hard hat (rigid safety helmet, any colour) is on the head.
- `no`: the head is visible enough and there is **no** hard hat: bare head, cap, hood, beanie, hair, hat held in
  the hand or hanging on the belt.
- `unclear`: head not visible (cut off, turned away and hidden, occluded, too small, too blurred), or the crop
  does not show this person.

`vest`:
- `yes`: a high-visibility vest or hi-vis jacket (fluorescent yellow/orange/green, usually with reflective
  stripes) is worn on the torso. A vest of any other colour (red, pink, blue, ...) **with reflective stripes**
  is also `yes` (safety vests with retroreflective tape, as in CSA Z96 class 1; rule added 2026-12-17 after
  annotators split on red vests).
- `no`: torso visible and no hi-vis garment. A plain yellow or orange T-shirt **without** reflective stripes is
  `no` only if you are sure it is not hi-vis; otherwise `unclear`.
- `unclear`: torso not visible or you cannot tell.

Rules:
- Judge each cell on its own image. Do not copy the previous cell's answer: people put hats on and take them off.
- If a cell's crop shows a different person than the track's other cells (the box jumped), label that cell
  `unclear` for both and add its time to `box_jumps` for that track.
- A track that is not a person at all (a mannequin, a poster, a machine, a reflection) gets `"is_person": false`
  and no samples.

## Same person

Look at the identity sheets. Two tracks are the same person when the clothing, build and position agree and
their time spans **do not overlap** (one ends, the other starts later). List each such group once:
`"same_person": [[3, 9], [5, 12, 14]]`. Tracks that overlap in time are never the same person. When in doubt,
do not merge.

## Missed people

On the overview sheets, list every person who has **no box** in a frame where they are clearly visible, with
the time printed on that frame, a short location and, if you can see it, the helmet state:
`{"t": 4.0, "where": "left edge, on scaffold", "helmet": "no"}`. Ignore people smaller than a fingertip on the
sheet.

## Output

Write exactly one JSON file at the path the task gives you (`annotation/labels/<annotator>/<clip>.json`):

```json
{
  "clip": "c001",
  "annotator": "a1",
  "tracks": {
    "3": {
      "is_person": true,
      "samples": {"0.0": {"helmet": "yes", "vest": "yes"}, "0.5": {"helmet": "unclear", "vest": "yes"}},
      "box_jumps": []
    },
    "8": {"is_person": false, "samples": {}, "box_jumps": []}
  },
  "same_person": [[3, 9]],
  "missed_people": [{"t": 4.0, "where": "left edge, on scaffold", "helmet": "no"}],
  "notes": "anything that made labelling hard"
}
```

- Sample keys are the times listed in `task.json`, written exactly as there (one decimal). Every listed time of
  every person track must be present.
- Then run `python annotation/validate_labels.py annotation/labels/<annotator>/<clip>.json` and fix every error
  it reports until it prints `OK`.
- Do not read other annotators' label files.
