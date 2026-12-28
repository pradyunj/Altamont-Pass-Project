# daboisv1 benchmarks

## Video comparison · 39 clips

On the same 2,516 frames, **daboisv1 found 2,137 of 2,679 labeled birds** and produced 82 false boxes. It made 93 accurate moving-bird forecasts, up from 45 for the original Dabois system.

| System | Precision | Recall | False boxes | ID switches | Accurate moving forecasts / 391 |
|---|---:|---:|---:|---:|---:|
| **daboisv1** | 96.3% | 79.8% | 82 | 10 | 93 |
| Original Dabois | 88.5% | 78.7% | 274 | 34 | 45 |
| Soup70 | 88.1% | 77.5% | 279 | 37 | 45 |
| Pure | 92.7% | 75.8% | 161 | 37 | 40 |
| V2 | 92.2% | 77.2% | 175 | 34 | 38 |
| Stock YOLO11s | 96.3% | 19.6% | 20 | 10 | 4 |
| Stock YOLO11n | 87.9% | 7.9% | 29 | 1 | 6 |

These are full-system results on FBD-SV development clips. The stock models used the pretrained COCO bird class. Earlier systems used the same fast-start tracker and five-point forecast. The current system uses the updated tracker and optical flow. Counts of false boxes and ID switches depend on how often a system finds a bird.

Each detection must overlap a unique label by at least 0.50 IoU. A moving bird travels at least 16 pixels in 0.20 seconds (five frames at 25 FPS). A forecast counts as accurate if its center is within 16 pixels of the future center and every observation used in the fit matches the same bird. Missing forecasts count as misses.

## Forecast update · 119 clips

This comparison holds detections and track IDs fixed and changes only the forecast. It includes the 39 clips above and 80 additional clips.

| Measure | Previous predictor | Updated predictor |
|---|---:|---:|
| Accurate moving forecasts / 1,773 | 270 (15.2%) | 301 (17.0%) |
| Accurate forecasts across all speeds / 4,719 | 2,654 | 2,772 |
| Median moving error on 1,318 issued forecasts | 30.85 px | 29.31 px |
| Tracks with consecutive accurate moving forecasts | 40 | 37 |
| False movement predictions / 2,632 | 135 | 72 |
| False boxes across 7,271 frames | 454 | 454 |
| Empty frames flagged / 1,180 | 43 | 43 |
| Forecasts from unmatched boxes | 431 | 431 |

A false movement prediction means the predicted displacement was at least 16 pixels while the labeled bird moved less than 16 pixels.

| Clip group | Moving opportunities | Previous hits | Updated hits |
|---|---:|---:|---:|
| Original 39 | 391 | 85 | 93 |
| 40 used for refinement | 762 | 113 | 121 |
| 40 checked after freezing the rule | 620 | 72 | 87 |

The 80 additional clips came from the detector training split. Each had at most one labeled bird per frame. Scoring assumed one identity during each continuous run of labels. These development results do not establish performance at unseen sites or in live operation.

## Synthetic crop checks

A bright-patch detector tested crop placement, decoding and matching. These generated videos contained two candidate regions per frame. The numbers below measure the replay code.

| Experiment | One crop | Two crops | Unmatched boxes |
|---|---:|---:|---|
| Dec 26, 2026 · four 12-frame clips | 12/36 | 24/36 | 0 with one crop, 24 with two |
| Dec 27, 2026 · seven 8-frame clips before screening | 16/48 | 48/48 | Unreported |
| Dec 27, 2026 · after excluding camera A | 16/32 | 32/32 | 8 extra with two crops |

On Dec 26, only one clip gained matches and 49 tests passed. On Dec 27, 51 tests passed. Cameras A and B each had two clips with second-crop targets. Camera C had two with first-crop targets. Camera D had one unlabeled distractor. Excluding training-linked camera A reduced the recall gain from 66.7 to 50 percentage points. Only two positive camera groups remained. The 95% interval spanned 0–100 percentage points across 2,000 group bootstrap draws with seed 415.
