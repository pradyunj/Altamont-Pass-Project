# Altamont Pass experiments

## December 27, 2026: Screen sources before comparing detectors

Add `--sources PRIVATE.csv --weight-sha256 TRUSTED_DIGEST` to the
weighted crop command below (Python 3.11+). Use a private CSV with
header `clip,split,camera,sha256`, one unique video stem per row,
split `train` or `development`, reviewed camera group and MP4 SHA256.
Use the union of training sources across candidates; keep only
development masks in the replay folder. No official test inputs.

Camera and identical-content links propagate quarantine transitively.
Eligible MP4s and weights must match their digests before model loading.
Training hashes and group labels are declarations; verify their provenance
separately. Re-encodes can escape exact hashing. Compare sample_sha256
across models to check clip names, indices, decoded frames, masks and
labels. Screened runs bootstrap whole retained groups (2,000 draws,
seed 415); no interval with fewer than two positive groups.

**Synthetic check, 51 tests passed.** Seven eight-frame MP4s used
two motion candidates and a crop-only bright patch detector. Cameras
A and B each had two clips with second-crop targets, C two with first-
crop targets, D one with an unlabeled distractor. A was marked training-linked.
Before screening: 16 to 48 matches out of 48. After excluding A: 16 to
32 out of 32, eight extra unmatched boxes. The apparent gain fell from
66.7 to 50 percentage points. The screened 95% interval was 0–100 points:
only two positive groups. This illustrates sampling sensitivity, not
detector performance. No public or field video scored.

Next: reconcile the private training manifests with camera provenance,
then require matching sample fingerprints across stock and custom replays.
Measure timing separately and use reviewed field intervals for warnings.

## December 26, 2026: Does the second crop help?

Use `python testing.py --crops DIR --weights LOCAL.pt --stride 11`
with trusted weights and source-screened development clips only.
Each clip needs an MP4 and matching clip_frame.png masks and pixel
xyxy text labels. Without weights the command compares placement only.

The weighted replay shares full-frame and crop predictions across
methods, then merges each method independently. Compare extra calls,
matches gained and lost by bird size, misses inside and outside crops,
and unmatched boxes including empty frames. The paired interval
resamples clips, not independent camera groups. Shared inference
does not measure runtime latency.

**Synthetic check only:** 49 tests passed. Four generated 12-frame
MP4s used a crop-only bright patch detector, two candidate regions,
and labels in the first, second, neither, or no region respectively.
One crop matched 12/36 labels with zero extras; two matched 24/36
with 24 extras. Only one clip gained matches. This checks decoding,
coordinate offsets and scoring, not bird detection or warning rates.

Next: verify checkpoint digests and exclude training-linked cameras
before comparing stock, v2 and both v4 candidates on identical clips.
Measure latency separately. Keep official tests sealed. Field warning
rates require verified crossings and quiet intervals with provenance.
