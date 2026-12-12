# Group 9 experiment history

This document records what the team set out to build, how the prototype changed through the workshops, which approaches failed, what we changed in response, and what remains unfinished. It is intended as a project narrative as well as a record of the evidence. Detailed implementation notes remain in `docs/WS1_aanpak.md`, `docs/WS2_detectie.md`, `docs/WS4_tracking_en_sync.md`, `docs/WS5_ok_nok.md`, and `docs/WS6_ocr_en_score.md`.

## The system we are building

The software prototype processes three synchronized views of bottles on a conveyor. It aims to give every bottle one cross-camera ID, classify visible condition as OK/NOK, read tare weight and certification year, and combine those results into a bottle-level decision. The work uses offline recordings; no on-site deployment is part of this prototype.

The pipeline is:

```text
video frames → bottle detection → per-camera tracking → cross-camera synchronization
             → bottle crops → OK/NOK classification + OCR → bottle-level report
```

The current three views are `front`, `back_left`, and `back_right`. The top camera is not used yet.

## Timeline and changes

### WS1 — Define the problem and how to measure it

We started with a software-only camera inspection concept. The important unit is one bottle, not one image: the same bottle appears in many frames and cameras, so all results must ultimately be combined and compared against that bottle’s ground-truth row.

We separated the task into detection, tracking, camera synchronization, visible-condition classification, OCR, and a final decision. We chose bottle-level NOK recall, tare error and coverage, year validity decisions, and end-to-end speed as useful measures. A missed unsafe bottle matters more than a false alarm, but Primagaz still needs to set acceptable targets.

The assignment was scoped as a software prototype using recorded video. The team did not build or deploy a physical reject mechanism on the line. WS3 was a personal CNN assignment, and WS7 belongs to another team member’s work, as noted in `docs/README.md`; the project history below follows the shared bottle-inspection pipeline documented in this repository.

### WS2 — The first detector and the domain-gap failure

**First attempt:** We tried a pretrained COCO YOLO model on a Primagaz bottle photo. It called the bottle “toilet” at low confidence (0.15), so the pretrained generic classes were not useful for this object.

**Second attempt:** We fine-tuned a small Ultralytics YOLO26n model on a public Roboflow gas-tank dataset. It scored about 0.98 mAP50 on its own validation split. That result looked strong, but the web photos differed from the fixed Primagaz factory views. On a Primagaz test set, the web-trained detector reached only 0.32 mAP50; in the 14_55 tracking run it found only 24 of 112 bottles and also mistook rails or boxes for bottles. The public dataset has augmented variants, so random image-level splitting could also put near-duplicate images in train and validation. Its in-domain score was therefore not evidence of factory readiness.

**Change:** We used the lecturer-provided bottle crops to create labels on their source video frames. The crop filenames identify recording, camera, bottle and frame; matching each crop back to the full frame gives a bottle bounding box. We added visible neighboring bottles selectively, then split by bottle ID and time block so crops of one bottle do not leak across train, validation and test. We trained a second YOLO26n detector on 14_55 Primagaz frames.

**Saved test result:** precision 0.9927, recall 0.9724, mAP50 0.9898, and mAP50–95 0.9492 on held-out detector frames. The training images come from one recording, so testing on a separate recording remains important.

### WS4 — Synchronize the same bottle across cameras

The early demo created three simulated views from crops and time windows of one public video. It showed how IDs could be drawn in multiple panels, but it did not test independent cameras. We replaced that demonstration-only approach with a pipeline for the real three-camera Primagaz recordings.

**Per camera:** YOLO detections are passed to Ultralytics ByteTrack (every second frame) to maintain local track IDs. These IDs are camera-specific: a local ID in `front` is not automatically the same bottle as that number in `back_left`.

**Across cameras:** We estimate each camera’s frame offset relative to `front`, keep the largest bottle box per frame, and align repeated combinations of local track IDs. A combination must persist for six consecutive observations before it starts a new bottle. We tested a more permissive robust mode, but it sometimes merged neighboring bottles; the stricter mode was therefore selected for the main pipeline.

| Recording | Evidence from the saved evaluation |
|---|---|
| 14_55 | Strict mode found 110 bottles against 112 workbook entries. Against 107 reference-frame bottles, it matched 106 one-to-one with the exact workbook ID. |
| 14_32, excluded from detector training | Synchronization found 173 bottles against 174 workbook entries. The project notes report 172 of 173 detected bottles assigned the correct workbook ID by color-sequence alignment. |

This is much stronger than the old web detector. It is not perfect: counts can be wrong, adjacent bottles can merge, and a miss or duplicate can affect later matching. The 14_32 mapping uses color order because lecturer reference frames were available only for 14_55. Direct reconciliation with the shared AWS per-bottle logfile still needs confirmation.

### WS5 — Build the OK/NOK classifier

We used the lecturer’s labelled OK/NOK image set (1,005 OK and 226 NOK images) and bottle crops from 14_55 labelled with the visual `classification` field. We grouped crops by bottle to avoid leakage, held out 14_32 for the video test, and oversampled NOK crops during training because NOK examples were less common.

The baseline is YOLO26n-cls at 224 px. Training was allowed up to 40 epochs, with early stopping; it stopped after 12 and selected epoch 4. Training loss continued to fall while validation loss fluctuated upward, a sign that the model was beginning to overfit. We selected a NOK threshold of 0.32 from the validation set using F2, which weights NOK recall more heavily than precision.

Each bottle has up to 15 crops (five time samples from each of three cameras). Averaging all 15 NOK probabilities diluted damage visible from only one side and found just 1 of 6 NOK bottles in 14_32. Using the mean of the top three crop probabilities improved that to 5 of 6.

| 14_32 visual-label evaluation | Result |
|---|---|
| NOK bottles found | 5 of 6 (83.3% recall) |
| NOK precision | 5 of 6 (83.3%) |
| False alarms | 1 among 167 visually OK bottles |
| Main limitation | Only six NOK bottles were in this test, so one case changes recall by about 16.7 percentage points. |

The classifier found only 3 of 15 bottles marked NOK by the operator. This is not necessarily a visual-model failure: operator status can include reasons that are not visible in the crops, such as unreadable tare or an expired year. We must not treat operator status as a clean visual-damage label without clarifying the rejection reasons.

### WS6 — Read tare/year and combine the result

EasyOCR reads up to three crops per camera (nine per bottle). We narrowed processing to the bottle shoulder where the inkjet print appears, converted to grayscale, enhanced contrast, combined text fragments on a line, and parsed tare/year patterns. We added rules to avoid confusing the bottle’s net-weight sticker with tare. Weighted voting combines readings from crops; a value with no supporting reading is reported as unread.

On the held-out 14_32 recording:

- Tare was read for 46 of 132 bottles with known readings (34.8% coverage); 97.8% of readings were within 0.1 kg, with 0.122 kg mean absolute error.
- Year was read for 55 of 113 bottles with known years (48.7% coverage); 89.1% of readings were exact and 96.4% produced the correct valid/expired decision.
- The combined ranking score was 67.3/100. The rule “visually NOK or year < 2025 means push out” caught 5 of 15 operator-pushed bottles and raised 5 false alarms among OK bottles.

The main OCR problem is coverage: the print is often blurred, curved, occluded, or on the side not visible to a camera. OCR also takes about 5.7 seconds per bottle on the tested 6 GB laptop GPU, while the line rate is about one bottle every four seconds. The current offline system is therefore not a real-time line solution.

### Teamwork and handoffs

The repository history shows the implementation being divided into technical workstreams: detector training, multi-camera tracking and synchronization, OK/NOK classification, OCR and scoring, and documentation. These arrived as feature branches or workshop commits and were connected through shared scripts and per-bottle CSV/JSON outputs. That gave each step a defined input and output, so later work could reuse earlier detections and tracks instead of rerunning every expensive step.

The records do not identify which named teammate owned each technical workstream, so this history does not assign individual credit. The current OCR improvement is a specific handoff reported by the team: a teammate has made a stronger OCR approach, but it has not yet been pushed into the shared repository. We therefore do not include its performance in the verified results. The next collaboration step is to push the code, agree on the output format, integrate it, and compare it on the same held-out recordings.

### Current demo plan

The demo renderer now has a dashboard layout for three synchronized camera views and a bottle summary panel with the global ID, visual OK/NOK output, tare, certification year, and the prototype routing rule. It labels the video as recorded playback with precomputed results. This presents the kind of interface a live installation could use without claiming the current prototype runs live.

The dashboard has not yet been rendered against the final videos. The Primagaz recordings are not present in the current `data/raw/primagaz/` folder, and the improved OCR is still awaiting a shared push and evaluation. Once those inputs are available, the team can run the final recordings through the pipeline, inspect the bottle-level outputs, and render a short playback segment for the presentation.

## Latest teammate-provided comparison slide

The screenshot shared on 10 December reports these side-by-side results for a “First Video” and a “New Test Video.” The screenshot does not show recording IDs, model filenames, ground-truth method, sample counts for damaged bottles, or the formula for the overall score. No matching per-video CSV/JSON outputs were found in the repository at the time this note was written. Treat these as team-reported results, not independently reproduced metrics.

| Measure shown in screenshot | First video (154 bottles) | New test video (120 bottles) |
|---|---:|---:|
| Bottles tracked and matched | 154/154 (100%) | 116/120 (97%, 0 extra) |
| Damaged-bottle detection | 98.1% accurate | 100% accurate (all caught) |
| Empty-weight reading | 36.2% read; median error 0.0 kg | 38.5% read; median error 0.0 kg |
| Expiry-date check | 95.0% valid/expired decisions right | 92.9% valid/expired decisions right |
| Overfilled bottles | 0.65% (one bottle) | 0.83% (one bottle) |
| Overall Primagaz score | 55.9/100 | 71.1/100 |

These counts do not map directly to the saved 14_55 and 14_32 evaluations (112 and 174 workbook bottles respectively). The two extra recordings may be different clips or use a different counting window. Before presenting the slide as a verified comparison, record the clip IDs, exact model versions, metric denominators/definitions, and the per-bottle evaluation outputs. The saved 14_32 ranking score of 67.3/100 uses the formula in `docs/WS6_ocr_en_score.md`; do not compare it directly with 71.1 unless the same formula and ground truth were used.

## Main lessons

1. A high score on generic web images did not transfer to factory cameras. Training on real, representative frames fixed the largest detection failure.
2. Splitting by bottle/source matters. Near-duplicate crops across splits can make evaluation look better than generalization really is.
3. Synchronization needs both good detections and careful matching. The strict sequence rule outperformed the more permissive mode on adjacent bottles.
4. Bottle-level aggregation matters. The top-three crop score preserved evidence of damage that averaging every view diluted.
5. Visual NOK and operator NOK are different labels. Ask Primagaz what causes rejection before claiming the classifier reproduces the operator.
6. OCR’s coverage and runtime are still limiting. Correct readings are useful, but a value that is often unread cannot yet support automatic decisions.
7. The latest slide is promising but needs its recording IDs, scoring method, and underlying per-bottle outputs attached to make the comparison reproducible.

## Problems, responses and remaining work

| Problem we encountered | What we changed | What remains |
|---|---|---|
| Generic pretrained model did not recognize factory bottles. | Fine-tuned YOLO on public gas-tank images, then rebuilt the detector dataset from Primagaz crops mapped onto source frames. | Validate on more independent recordings. |
| Strong public-data validation did not transfer to factory cameras. | Used real Primagaz camera frames and separated data by bottle ID/time block. | The saved detector test frames still come from one recording. |
| Per-camera track IDs could not identify the same bottle across views. | Estimated camera time offsets and joined persistent track combinations using a strict rule. | Confirm the 14_32 workbook mapping against the shared AWS per-bottle log. |
| A permissive synchronization mode sometimes merged adjacent bottles. | Kept the stricter synchronization mode for the main pipeline. | Edge cases with missed detections can still cause counts or IDs to drift. |
| Averaging all crops hid damage visible from only one angle. | Used the mean of the three most suspicious crop scores. | The held-out test contains only six visually NOK bottles. |
| Operator rejects include reasons the visual classifier cannot see. | Evaluated visual labels separately from operator status. | Confirm rejection causes and priorities with Primagaz. |
| OCR often cannot read blurred, curved, occluded or turned-away print, and it is slow. | Cropped around the print, enhanced contrast, combined text fragments and voted across views. | Coverage and speed remain too low for the line. Evaluate the teammate’s improved OCR after it is pushed. |
| A newer two-video scorecard has no traceable source outputs in this checkout. | Kept it separate from the reproducible 14_55/14_32 results. | Record clip IDs, model versions, metric definitions, denominators and per-bottle outputs before claiming it as verified. |

## Current project status

The repository contains an offline pipeline for detection, per-camera tracking, cross-camera matching, OK/NOK classification, OCR, bottle-level scoring and demo rendering. The strongest verified story is the improvement from a web-trained detector that found only 24 of 112 bottles in one 14_55 run to an in-domain detector and synchronization setup that found 173 of 174 bottles on the 14_32 recording and mapped 172 of 173 detected bottles to the workbook ID by color sequence.

The prototype still needs more evidence before it can support a real production decision. In particular, OCR coverage and runtime are limiting, the small NOK test set makes classifier recall uncertain, operator rejection criteria need clarification, and performance needs to be reproduced on the final recordings with the final OCR model. The planned dashboard is a presentation aid for recorded results, not proof of live operation.

## Current model/data handling

The local files `models/primagaz_detector.pt` and `models/ok_nok_best.pt` are ignored by Git because they were trained using NDA-protected Primagaz material. Do not remove that protection or upload those weights to the public repository. The repository contains training settings, summary metrics, scripts, and non-sensitive evaluation reports instead.

## GitHub issue follow-up

The GitHub issue integration available in this workspace can read issues but currently rejects edits/closures with HTTP 403. The issue page has therefore **not** been changed by this note. Suggested updates for the team to apply:

| Issue | Suggested action |
|---|---|
| [#1 Per-video tracking](https://github.com/Nandrotte/Team-09-AI-Applications/issues/1) | Close as complete for current prototype; mention ByteTrack per-camera results and that the virtual-line prototype was replaced. |
| [#2 Synchronized global IDs](https://github.com/Nandrotte/Team-09-AI-Applications/issues/2) | Close as validated on 14_55 and 14_32, while retaining the limitations above. |
| [#3 AWS logfile reconciliation](https://github.com/Nandrotte/Team-09-AI-Applications/issues/3) | Keep open; report workbook/reference-frame progress and confirm whether it is the same as the AWS log. |
| [#4 Grouped public-data split](https://github.com/Nandrotte/Team-09-AI-Applications/issues/4) | Close as superseded/not planned for the current pipeline; keep the leakage caveat in the historical report. |
| [#5 Primagaz detector evaluation](https://github.com/Nandrotte/Team-09-AI-Applications/issues/5) | Close as complete with test metrics and the one-recording training limitation. |
| [#6 OK/NOK baseline](https://github.com/Nandrotte/Team-09-AI-Applications/issues/6) | Close as baseline complete; note six NOK test cases and link the new scorecard follow-up. |
| [#7 Primagaz rejection criteria](https://github.com/Nandrotte/Team-09-AI-Applications/issues/7) | Keep open; assign an owner and request the missing rejection reasons/error priorities. |
| [#8 Repository documentation](https://github.com/Nandrotte/Team-09-AI-Applications/issues/8) | Close as complete; docs and script naming have been updated. |

**Proposed new issue:** “Reproduce and document the new two-video scorecard.” Ask for the two recording IDs, model versions, exact label/denominator definitions, scoring formula, and per-bottle result files. Then reconcile the slide with the saved 14_55/14_32 reports before publishing it as a validated result.

## Where to look next

- Project overview and run instructions: `docs/README.md`
- Detector iterations and domain-gap evidence: `docs/WS2_detectie.md`
- Per-camera tracking and synchronization: `docs/WS4_tracking_en_sync.md`
- OK/NOK dataset, overfitting, threshold, and test: `docs/WS5_ok_nok.md`
- OCR metrics and ranking-score definition: `docs/WS6_ocr_en_score.md`
