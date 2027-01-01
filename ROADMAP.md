# Detector evaluation

See [benchmark.md](benchmark.md) for prior development results. The DaboisV1 replay changed tracking too, so it cannot isolate the effect of detector weights.

## December 28 — paired comparison

Run `python testing.py --compare stock.json candidate.json` on two new screened `--crops` reports. Use the same code, stride and development inputs, with `--weights`, `--weight-sha256` and `--sources` for each. Include the union of known training sources in screening. Matching hashes check the sampled data and camera grouping, not the completeness of training records. Compare thresholds before interpreting results.

67 tests passed. Synthetic CLI check only: with 10 labels across three groups (two positive), recall rose from 4/10 to 6/10 with two extra unmatched detections. One group improved, one worsened. The camera bootstrap interval spanned −50 to +37.5 percentage points. This checks the calculation, not model performance.

## December 29 — what did the second crop change?

The crop replay now reports `second_crop` transitions from compact to selective. Check newly enclosed labels separately from those already inside the first crop and those outside both. Count losses as well as recoveries: merging can change matches. A remaining miss inside a crop needs a detector or merge review.

82 tests passed. In a synthetic 1280×720 mask with two motion regions and scripted matches, the second window enclosed two more labels: one recovered, one still missed. One miss stayed outside both windows. A separate mock replay counted two extra calls including an empty frame. No trained detector or field footage was used. Next, measure recoveries minus losses and extra unmatched detections per additional call on screened footage.

## December 30 — second crop cost

Screened replays now report net label matches and unmatched predictions per 100 extra calls, pooled and by anonymous camera group. Empty frames count. Zero calls give no rate. These are inference counts, not elapsed time or warning episodes.

83 tests passed. Synthetic counts: one camera gained four matches in 10 calls; another lost one in 90. Pooling gave three net matches and three additional unmatched predictions per 100 calls, hiding the loss on the busier camera. No public video or field results today. Check both rates by camera before choosing a crop policy, then measure wall time separately.

## December 31 — where warning time goes

Review reports now split missed deadlines on timed encounters into current-frame processing and waiting for earlier frames. The no-queue estimate keeps the same detections and removes waiting only. Untimed encounters stay in the source-time totals.

96 tests passed. Synthetic 20 fps replay: a warning at 15 s preceded entry at 16 s. At fixed costs of 40, 50, 51, 55 and 600 ms/frame, serial lead was 0.960, 0.950, 0.649, 0 and 0 seconds. With a 0.5 s requirement, processing alone lost one deadline and backlog lost another. These were scripted costs, not device timings, public video or field evidence. Next compare measured serial and latest-frame replay on the same reviewed clips; dropping frames may also change tracking.

## January 1 — false warning duration and quiet exposure

98 tests passed. Synthetic one-hour logs each had one false start, but warning time was 1 second (0.028%) versus 900 seconds (25%). Quiet reviews now count active seconds through the next timestamp, including holds, stopping at the last sample. Use continuous reviewed clips; each clip starts independently.

With zero starts in 0.25, 1 and 30 synthetic hours, one-sided 95% upper bounds were 11.98, 3.00 and 0.100 starts/hour. This assumes independent events at a constant Poisson rate. Compare site-days separately when clutter clusters. No public video or field rate measured. Next collect continuous reviewed quiet time across cameras and weather, reporting both duration and frequency.

## Next

1. Verify private checkpoint hashes and training manifests. On unseen development cameras compare stock and candidate weights with full, compact and selective crops. Separate missed coverage from missed enclosed birds.
2. Hold tracking fixed and measure forecast support, lead time and false warning episodes per reviewed hour. Benchmark latency separately on priced hardware.
3. Verify permission, provenance and reviewed labels before evaluating Altamont footage. No new public video or field measurements this run. Keep official splits sealed until the protocol is frozen.
