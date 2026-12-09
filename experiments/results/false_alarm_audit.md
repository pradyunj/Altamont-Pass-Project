# False-alarm audit (two-stage system, FBD-SV test videos)

96 false alarms picked at random (seed 0) from the 906 the test reported, checked by eye.
Contact sheets: `false_alarm_audit_1.jpg`, `false_alarm_audit_2.jpg`. The red box is the detection; tile numbers match `false_alarm_audit.tsv`.

| What it actually was | Count | Share | Tiles |
|---|---|---|---|
| Real bird with no label (mostly perched; FBD-SV only labels flying birds) | 33 | 34% | 1 2 4 8 11 15 19 21 22 24 25 26 32 34 40 43 45 46 48 49 53 56 57 59 64 72 75 84 85 87 89 90 91 |
| Camera's on-screen clock digits | 23 | 24% | 3 7 17 27 28 35 36 38 44 47 54 55 62 65 66 67 69 70 83 86 93 94 95 |
| Tree trunk, bark, leaves, branches, poles | 29 | 30% | 6 9 10 12 16 18 23 29 30 31 33 39 42 50 52 58 60 61 63 68 71 73 74 77 78 79 81 88 92 |
| Too unclear to call | 11 | 11% | 5 13 14 20 37 41 51 76 80 82 96 |

Takeaways
- About a third of the reported "false alarms" are real birds, so the true false-alarm rate is roughly 55-65% of the reported one.
- Clock digits are the single biggest real mistake. Turbine cameras can turn the overlay off, mask it, or the detector can be retrained with it as a negative.
- Background clutter (trees, poles) is the other real mistake. Turbine views are mostly sky, which should help, but this needs turbine footage to confirm.
