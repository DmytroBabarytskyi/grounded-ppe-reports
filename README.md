# Grounded PPE Incident Reports from Video — benchmark, outputs and evaluation code

Data and evaluation code for the paper *Grounded PPE Incident Reports from Video: Temporal Confirmation and
Deterministic Verification of Track-Cited Claims* (D. Babarytskyi, V. H. Ivanov, Kharkiv National University of
Radio Electronics).

With this repository you can recompute every number of the paper from the stored detector, tracker and language-model
outputs. No GPU or video is needed. The pipeline that produces those outputs from video (detector training and
inference, tracking, serving the language models) is not part of this release. The paper describes it, and the code
is available from the corresponding author on reasonable request.

## Contents

| Path | What |
|---|---|
| `data/clips.csv` | The 36 benchmark clips: Pexels page and file URL, author, licence, frames, fps, size, SHA-256 of the processed file |
| `fetch_clips.py` | Downloads and processes the clips as in the paper (optional; only for looking at the video) |
| `annotation/` | Annotation guide and annotator prompt, annotator labels, adjudication, agreement, human spot-check inputs; `compile_gt.py` builds `data/gt` from them |
| `annotation/hhw`, `annotation/hv` | Validation of the annotators on public labelled images (keys, labels, scores) |
| `data/gt/` | Ground truth: per-clip track-level PPE states and incidents |
| `data/preannotation/` | Person tracks (RF-DETR + ByteTrack) of the benchmark clips |
| `data/detections/` | PPE detections per track for each detector (RF-DETR-M, YOLO11s, YOLO11m) |
| `data/fa/` | Violation-free footage: tracks, detections, review of each clip and of each alarm |
| `data/reports/` | Report-model inputs (event logs) and outputs: Qwen3-4B, Phi-4-mini, Qwen3-14B, the VLM baseline, the LLM judges |
| `experiments/` | Event layer (`events.py`), claim verifier and scorer (`reports.py`), and the analysis scripts |
| `results/` | The JSON files the paper's tables and figures are taken from |

## Reproducing the results

Python 3.10+; only `review2.py` needs SciPy (`pip install -r requirements.txt`). Each script writes its file in
`results/`. Every script listed below reproduces the stored file exactly.

| Paper | Command | Output |
|---|---|---|
| Verifier self-test | `python experiments/reports.py selftest` | console |
| E2, cross-validated event layer | `python experiments/e2_split.py --det rfdetr_m_hh --det2 rfdetr_m_vest` (also `yolo11s_*`, `yolo11m_*`) | `e2cv_*.json` |
| E2, detector comparison (track and clip level) | `python experiments/yolom.py`, `python experiments/clip_test.py` | `yolom.json`, `clip_test.json` |
| E2, repeated alarms, smoothing, ID switches, torso rule | `e2_extra.py`, `idswitch.py`, `torso_rule.py` | same names |
| E2, false alarms on violation-free footage | `python experiments/fa.py`, `python experiments/review4.py` | `fa_tau0.3_sm2.0.json`, `review4.json` |
| E3/E4, report scores | `python experiments/reports.py score --source <dir in data/reports>` | `e3_<source>.json` |
| E3/E4, confidence intervals | `python experiments/bootstrap.py` | `bootstrap_r4.json` |
| Verifier robustness, time tolerance | `verifier_robustness.py`, `tol_sensitivity_r5.py` | same names |
| LLM judge baseline | `python experiments/judge.py score` (and `score _q14`) | `judge.json`, `judge_q14.json` |
| VLM baseline | `python experiments/vlm16.py` | `vlm16.json` |
| Ground truth from labels | `cd annotation && python compile_gt.py` | `data/gt/` |

The image-level detector scores (`e1.json`) and the speed measurements (`speed.json`, `fps_retrack.json`) come from
the pipeline and are included as results only.

## Licences

- **Data** (everything under `data/`, `annotation/` and `results/`): [CC BY-NC 4.0](LICENSE-DATA).
- **Code**: [PolyForm Noncommercial 1.0.0](LICENSE). Research, teaching and other non-commercial use is free.
- **Commercial use** of the data or code needs a separate licence from the authors.
- **Videos** are not redistributed. They remain under the [Pexels License](https://www.pexels.com/license/) of their
  authors, who are listed in `data/clips.csv`.

## Citation

See `CITATION.cff`. The paper reference will be added on publication.
