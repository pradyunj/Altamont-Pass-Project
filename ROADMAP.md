# Altamont Pass experiments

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
