# Altamont Pass Bird Monitor: Results (December 2026)

## Question

Can a low-cost camera and a small AI model find birds near a wind turbine early and reliably enough to slow the turbine before a protected bird reaches the blades, without slowing it for every leaf, cloud or crow?

## System under test

1. **Detector** (YOLOv8n-P2, 2.9 M parameters, 960 px input) finds anything that looks like a bird. Trained on NABirds close-ups plus FBD-SV-2024 surveillance video (360 training videos).
2. **Species classifier** (YOLOv8n-cls, 224 px) labels each bird at least 32 px across as Eagle, Vulture, Raven / Hawk or Other bird. Smaller birds are "Unidentified" and treated as a possible eagle.
3. **Motion check** keeps only detections that are moving. Birds that can hit a blade are flying. Its two settings were tuned on 40 held-back training videos, never on the test videos.
4. **Ignore regions**, drawn once per camera at install, drop detections on the camera's clock overlay.
5. **Tracking, flight prediction and the five-check decision** are unchanged (see README).

Runs at about 12 ms per frame on an Apple M4 (real time at 30 fps with room to spare).

## Test data

FBD-SV-2024 official test split: **4,715 frames from 83 videos the model never saw** (different scenes from training). 3,892 frames contain 4,327 labelled flying birds; 823 frames have none. A detection counts as a hit if it overlaps the labelled bird by at least 30% (IoU 0.3).

**How the numbers stay honest.** Every setting was fixed before the test videos were scored, and they were scored once (`training/final_eval.py`). Numbers in brackets are 95% intervals from 1,000 bootstrap resamples of whole videos. Frames from one video are not independent, so resampling frames would make the intervals look falsely narrow.

## Result 1: The new system finds birds the old one could not

| Birds found | Old 4-class model | Motion detection only (no AI) | **New system (final)** |
|---|---|---|---|
| Tiny (<16 px) | 0.0% | 67.4% | **44.8%** [35.5, 53.2] |
| Small (16–32 px) | 0.0% | 57.5% | **46.0%** [31.5, 62.0] |
| Medium (32–64 px) | 0.1% | 59.0% | **64.4%** [47.0, 86.0] |
| Large (64+ px) | 4.6% | 53.6% | **85.6%** [55.4, 95.5] |
| **All** | **0.4%** | 59.2% | **54.6%** [43.7, 64.8] |
| False alarms per frame | 0.09 | **173.9** | **0.13** [0.09, 0.18] |
| Bird-free frames with a false alarm | 4.6% | 93.8% | **8.0%** [1.7, 17.1] |
| False "Eagle" calls per 1,000 frames | 13.8 | n/a | **4.2** [0.7, 9.3] |

- The old model was effectively blind to distant birds (0.4%). The new system finds about half of all birds and 86% of close ones.
- Motion detection alone finds slightly more birds but raises about 174 false alarms per frame, so it cannot drive a turbine on its own. The AI is what makes the system usable.
- False eagle calls, the ones that would stop a turbine for nothing, fell by 70%.
- The intervals are wide (recall 44–65%) because results vary a lot from video to video. 83 videos is enough to show the jump from the old model, but not to pin the recall down to within a few points. More test videos would narrow them.

Files: `fbdsv_baseline.txt`, `fbdsv_motion_baseline.txt`, `final_eval.txt`.

## Result 2: What the "false alarms" really are

96 random false alarms checked by eye (`false_alarm_audit.md`, with image sheets):

| Actually was | Share |
|---|---|
| A real bird the dataset did not label (mostly perched; FBD-SV only labels flying birds) | 34% |
| The camera's on-screen clock | 24% |
| Trees, bark, leaves, poles | 30% |
| Too unclear to tell | 11% |

So the true false-alarm rate is roughly half to two-thirds of the measured one. A turbine camera can switch its clock overlay off, and a sky-facing view has far less tree clutter than these test videos.

## Result 3: What each part adds (ablation)

Each row adds one part to the AI. Changes come from resampling the same videos for both systems, so differences between videos cancel out.

| | Birds found | False alarms (total) | False alarms per frame | Change in false alarms per frame |
|---|---|---|---|---|
| AI only | 55.0% [44.1, 65.4] | 906 | 0.192 | |
| + clock mask | 55.0% | 649 | 0.138 | −0.055 [−0.141, 0.000] |
| + motion check | 54.6% | 810 | 0.172 | −0.020 [−0.041, −0.005] |
| **+ both (final)** | **54.6%** | **610 (−33%)** | **0.129** | **−0.063 [−0.149, −0.005]** |

- **Clock mask:** removes 257 false alarms and costs no birds. All of them come from one camera (2 test videos). On those 2 videos the gain is certain, but because it is concentrated in so few videos, the interval reaches 0.
- **Motion check:** a small but real gain, with an interval that excludes zero. It cuts about 10% of false alarms for 0.5 points of recall [0.1, 1.1].
- **Correction to an earlier result.** An earlier version of this report said the motion check cut false alarms by 21%. Its settings had been tuned on these same test videos. Re-tuned on 40 held-back training videos (`motion_tuning.txt`, with the selection rule fixed in advance), the old setting would have lost 5.4 points of recall there, so a gentler setting was chosen. The honest gain is about 10%, not 21%.

Files: `motion_tuning.txt`, `final_eval.txt`.

## Result 4: Controlled experiment on distance and haze

The same 115 real birds (from 19 test videos, at most 8 per video, each at least 48 px) were tested again while changing one thing at a time:

- **Distance:** the scene around the bird was shrunk to simulate the bird being further away. This was done two ways:
  - **Clean:** shrinking only.
  - **Realistic:** shrinking, then adding what a real long-range camera adds:
    - lens blur (σ 0.8 px)
    - sensor noise (σ 3 levels)
    - distance-dependent atmospheric contrast loss for a clear day with 20 km visibility (Koschmieder's law)
    - video compression (JPEG quality 75)
- **Haze:** contrast was reduced toward a pale sky colour, at the bird's original size.

Model, threshold and frames were held fixed. Distances assume a 2 m wingspan eagle and a 1280 px camera with a 60° lens. Brackets are 95% intervals from resampling whole videos.

![Detection vs distance and haze](distance_experiment.png)

| Bird size | Eagle distance | Detected (clean) | **Detected (realistic)** |
|---|---|---|---|
| 60 px | 37 m | 81.7% | **79.1%** [65.9, 90.7] |
| 41 px | 54 m | 79.1% | **74.8%** [58.6, 89.2] |
| 30 px | 75 m | 76.5% | **68.7%** [50.4, 85.0] |
| 21 px | 108 m | 60.0% | **53.9%** [34.0, 74.3] |
| 15 px | 153 m | 38.3% | **32.2%** [12.6, 53.8] |
| 10 px | 222 m | 12.2% | **5.2%** [1.6, 9.3] |
| 7 px | 317 m | 0.0% | **0.0%** |

| Range where detection falls to | Clean | **Realistic** |
|---|---|---|
| 60% | 108 m [77, 153] | **93 m** [52, 137] |
| 50% | 127 m [93, 168] | **115 m** [76, 158] |

| Haze (contrast removed) | 0% | 30% | 50% | 70% | 85% |
|---|---|---|---|---|---|
| Detected | 81.7% | 73.0% | 48.7% | 20.9% | 2.6% |

**What this means for a real turbine.**
- A golden eagle gliding at about 15 m/s covers 225 m in the 15 seconds the simulated turbine needs to slow down.
- With this camera the system is reliable (60%) only to about 93 m, possibly as little as about 50 m. That gives roughly 4–6 seconds of warning.
- Detection depends on how many pixels the bird covers. Three times the pixels, from a 4K camera (3840 px) or a 3× narrower lens, should move the 60% point to roughly 280 m. That is enough range, and it is a hardware fix rather than a model fix.
- Haze cuts detection as much as distance does, so a deployment needs a clear-weather check, or a policy to slow down sooner when visibility is poor.
- The wide intervals come from using only 19 videos. Adding birds from more videos is the cheapest way to tighten them.

Files: `distance_experiment.csv`, `distance_experiment_range.csv`, `distance_experiment.png`.

## Limits (what a judge should ask about)

1. **No wind-turbine footage yet.** All tests use general bird surveillance video. This is the biggest open question.
2. **No real eagle footage.** The demo clip `eagle_flying.mp4` appears to be a bird-shaped kite. Species accuracy on eagles comes from only 42 NABirds test photos.
3. **The clock mask was drawn by hand** from the first frame of the one test camera that has a clock overlay, the way an installer would set it up. No threshold was tuned. It helps only cameras that have an overlay.
4. **Simulated distance is still an approximation.** The realistic version adds blur, noise, haze and compression with typical values, but not heat shimmer, and the space around the shrunken scene is a flat colour. Treat the range as an estimate to confirm with a real long-range camera.
5. **Scenes unlike the training data are hard.** On held-out videos from the training scenes the detector scored mAP50 0.88. On the new test scenes it scored 0.54. New scenes are exactly what a new turbine site would be.
6. The turbine slowdown is a simulation.

## Next steps, in order of value

1. Film a real wind turbine, or get footage from an operator or research group, and run `training/false_alarms.py` on it. Label a few hundred frames and fine-tune.
2. Test a 4K or telephoto camera to confirm the predicted range gain.
3. Collect real eagle footage, especially golden eagles, which look like large hawks, to check species identification.
4. Re-tune the motion check on held-back turbine footage, where the background is mostly sky.

## How to reproduce

```bash
.venv/bin/python -m training.prepare_motion_split                          # tuning videos (held back from training)
.venv/bin/python -m training.tune_motion                                   # tune the motion check on them only
.venv/bin/python -m training.final_eval                                    # score the test videos once, with 95% intervals
.venv/bin/python -m training.motion_baseline datasets/fbd_sv/images/val    # non-AI baseline
.venv/bin/python -m training.distance_experiment                           # distance and haze, clean and realistic
.venv/bin/python -m training.audit_false_alarms datasets/fbd_sv/two_stage_val_mistakes.txt
```
