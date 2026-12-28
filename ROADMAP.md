# Detector evaluation

See [benchmark.md](benchmark.md) for prior development results. The DaboisV1 replay changed tracking too, so it cannot isolate the effect of detector weights.

## December 28 — paired comparison

Run `python testing.py --compare stock.json candidate.json` on two new screened `--crops` reports. Use the same code, stride and development inputs, with `--weights`, `--weight-sha256` and `--sources` for each. Include the union of known training sources in screening. Matching hashes check the sampled data and camera grouping, not the completeness of training records. Compare thresholds before interpreting results.

67 tests passed. Synthetic CLI check only: with 10 labels across three groups (two positive), recall rose from 4/10 to 6/10 with two extra unmatched detections. One group improved, one worsened. The camera bootstrap interval spanned −50 to +37.5 percentage points. This checks the calculation, not model performance.

## Next

1. Verify private checkpoint hashes and training manifests. On unseen development cameras compare stock and candidate weights with full, compact and selective crops. Separate missed coverage from missed enclosed birds.
2. Hold tracking fixed and measure forecast support, lead time and false warning episodes per reviewed hour. Benchmark latency separately on priced hardware.
3. Verify permission, provenance and reviewed labels before evaluating Altamont footage. No new public video or field measurements this run. Keep official splits sealed until the protocol is frozen.
