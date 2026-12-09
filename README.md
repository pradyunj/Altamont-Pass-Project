# Altamont Pass Bird Monitor

A camera system that watches the sky around a wind turbine, spots eagles, predicts whether they will fly into the blades, and slows the turbine down in time.

Golden eagles are regularly killed by turbine blades at Altamont Pass in California. Stopping turbines every time any bird appears wastes a lot of power, so this project tries to slow a turbine only when a protected bird is actually heading for it.

## How it works

Every video frame goes through these steps:

1. **Find the bird.** A small detector model finds anything that looks like a bird, down to a few pixels across. To save time it runs every 5th frame, and a lightweight tracker follows the bird in between.
2. **Check it's moving.** Birds that can hit a blade are flying. Detections that stand still, such as tree trunks or poles, are dropped. Parts of the picture set to be ignored for that camera (`IGNORE_REGIONS` in `altamont/config.py`, such as an on-screen clock) are dropped too.
3. **Identify the species.** A second model looks at a close crop of each bird at least 32 pixels across and labels it *Eagle*, *Vulture*, *Raven / Hawk* or *Other bird*. Smaller birds are *Unidentified bird* and treated as a possible eagle, to be safe.
4. **Settle on a species.** Each look at the bird adds a vote. The label shown is the one with the most votes, so it doesn't flicker between species. A bird that might be an eagle (a hawk or vulture lookalike) is treated as protected until it has been seen 3 times.
5. **Work out where it's going.** A Kalman filter smooths the bird's position and estimates its speed and direction.
6. **Decide if it's a threat.** The turbine slows only when all five of these are true:
   - the bird has been seen in at least 2 detector checks, so one stray detection can't trigger it
   - it is a protected species
   - its path crosses the blades
   - it will get there within 15 seconds
   - it is flying fairly straight, not circling

   A bird already inside the blade area always counts as a threat.
7. **Slow the turbine.** The blades turn edge-on to the wind ("feathering"), and stay that way for at least 5 seconds after the last threat. The turbine is simulated, but the blade angle can also be sent to a microcontroller over a serial cable.

## Quick start

Requires Python 3.9 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The trained models are not stored in git (model files are too large). Copy these into `models/` from the team's shared storage, or train your own (see [Training](#training)):

| File | What it is |
|---|---|
| `models/bird_detector.pt` | finds birds (one class, "bird") |
| `models/species_classifier.pt` | names the species of each bird found |
| `models/raptors.pt` | the older single model, used only if the two files above are missing |

Run the monitor on a video:

```bash
.venv/bin/python main.py path/to/video.mp4
```

Or on a webcam:

```bash
.venv/bin/python main.py webcam
```

On macOS, run it from the Terminal app the first time so macOS can ask for camera permission. Press **Q** in the window to quit.

### Useful options

| Option | What it does |
|---|---|
| `--pick-turbine` | Click the turbine hub, then a blade tip, on the first frame so the blade area matches the real turbine |
| `--turbine X Y RADIUS` | Set the hub position and blade length in pixels directly |
| `--every N` | Run the bird detector every N frames (default 5; 1 is most accurate, slowest) |
| `--headless` | Run without a window and only save the data |
| `--serial PORT` | Send the blade angle to a microcontroller, for example `/dev/tty.usbmodem1101` |
| `--ui-scale 1` | Use on non-Retina screens (default is 2 on macOS for sharp text) |

## Reading the dashboard

**On the video**

- **Dashed circle, "blade sweep":** the area the blades sweep through.
- **Heat glow:** shades from teal (safe) to red (danger) around the turbine, and gets stronger as the risk rises.
- **Corner brackets and tag:** the detected bird, its species and how sure the model is.
- **Dashed line with ✕:** the bird's predicted path and where it would reach the blades.
- **Grey line with "misses blades by …":** the path misses the turbine.
- **Banner, top left:** what is happening right now, in one sentence.

**In the sidebar**

- **Status:** *All clear*, *Bird spotted*, *Watching eagle* or *Slowing turbine*.
- **Collision risk:** a 0–100% score, plus a chart of the last 20 seconds.
- **Why this decision:** the five checks above, ticked when true. All five ticked means the turbine slows.
- **Turbine:** a live rotor icon, rotor speed and blade angle (0° catches the wind, 90° is feathered).

## Results so far

Full write-up: [`experiments/results/REPORT.md`](experiments/results/REPORT.md).

Tested on **4,715 frames from 83 bird videos the system never saw** (FBD-SV-2024 test split). Every setting was fixed before these videos were scored, and they were scored once. Brackets are 95% intervals from resampling whole videos.

| | Old single model | Motion detection only (no AI) | **Current system** |
|---|---|---|---|
| Birds found, all sizes | 0.4% | 59.2% | **54.6%** [43.7, 64.8] |
| Birds found, close (64+ px) | 4.6% | 53.6% | **85.6%** [55.4, 95.5] |
| Birds found, tiny (<16 px) | 0.0% | 67.4% | **44.8%** [35.5, 53.2] |
| False alarms per frame | 0.09 | 173.9 | **0.13** [0.09, 0.18] |
| False "Eagle" calls per 1,000 frames | 13.8 | n/a | **4.2** [0.7, 9.3] |

A controlled experiment (`training/distance_experiment.py`) shrank the same real birds to simulate distance. It then added the lens blur, sensor noise, haze and video compression a real camera would add. With a 1280 px camera and a 60° lens, the system finds 69% of eagle-sized birds at 75 m and 54% at 108 m. Detection falls to 60% at about 93 m [52, 137] and to almost none past 220 m. That is not yet enough warning for a fast eagle, and a 4K or telephoto camera is the predicted fix.

![Detection vs distance and haze](experiments/results/distance_experiment.png)

The species classifier is 90% accurate on 1,000 NABirds test photos and still 86% accurate when the bird is only 24 pixels across.

**Limits of these numbers:**

- No real wind-turbine footage has been tested yet. This is the most important next step.
- There's no real eagle footage either. The demo clip `eagle_flying.mp4` appears to be a bird-shaped kite, and there were only 42 test eagles.
- The intervals are wide because results vary a lot between videos; more test videos would narrow them.
- Distances are estimated from pixel size, and the turbine's slowdown is a simulation.

## Training

Datasets (download separately):
- [NABirds](https://dl.allaboutbirds.org/nabirds) for close-up photos with species labels
- [FBD-SV-2024](https://figshare.com/articles/dataset/FBD-SV-2024/27377595) for surveillance video of distant flying birds. It is marked for research use; check the terms before commercial use.

1. Prepare the data:

   ```bash
   .venv/bin/python training/prepare_nabirds.py /path/to/nabirds
   .venv/bin/python training/prepare_fbdsv.py /path/to/FBD-SV-2024
   .venv/bin/python training/prepare_detector.py      # one-class detector set: NABirds + FBD-SV
   .venv/bin/python training/prepare_classifier.py    # species crops, with low-res copies
   ```

2. Train the detector. This takes about 8 hours on an M4 iMac. Run the watchdog beside it: on Apple chips, long runs can slowly fill memory, and the watchdog restarts the run from its last checkpoint if that happens.

   ```bash
   .venv/bin/python training/train.py --data datasets/bird_detector/data.yaml --weights models/raptors.pt \
       --name bird_detector --imgsz 960 --batch 8 --epochs 25 --scale 0.5 --close-mosaic 5
   training/watchdog.sh bird_detector 25
   ```

   Then copy `runs/detect/runs/bird_detector/weights/best.pt` to `models/bird_detector.pt`.

3. Train the species classifier (about 30 minutes):

   ```bash
   .venv/bin/python training/train_classifier.py
   ```

   Then copy `runs/species_classifier/weights/best.pt` to `models/species_classifier.pt`.

4. Test:

   ```bash
   .venv/bin/python -m training.prepare_motion_split   # 40 videos held back from training, full frame rate
   .venv/bin/python -m training.tune_motion            # tune the motion check on those only
   .venv/bin/python -m training.final_eval             # score the test videos once, with 95% intervals
   .venv/bin/python -m training.distance_experiment
   ```

## Other tools

| Command | What it does |
|---|---|
| `.venv/bin/python benchmark.py video.mp4` | Measures speed for different settings and simulates turbine braking |
| `.venv/bin/python plot_telemetry.py experiments/results/<file>.csv` | Plots blade angle, rotor speed, flight path straightness and time to reach the blades from a saved run |
| `.venv/bin/python -m training.false_alarms <frames>` | Birds found by size, and false alarms, on any folder of labelled frames (use this on new turbine footage) |
| `.venv/bin/python -m training.hybrid_eval <frames>` | The same, with and without the motion check (no error bars; use `final_eval` for reported numbers) |
| `.venv/bin/python -m training.motion_baseline <frames>` | Scores plain motion detection, for comparison |
| `.venv/bin/python -m training.audit_false_alarms <list>` | Image sheets of false alarms to check by eye |
| `.venv/bin/python -m unittest discover -s tests -t .` | Runs the tests |

Each run saves a CSV of every frame to `experiments/results/`.

## Project layout

```
main.py               runs the monitor
benchmark.py          speed test and braking simulation
plot_telemetry.py     charts from a saved run
altamont/
  config.py           all settings: thresholds, turbine position, species classes
  detection.py        bird detection, species identification, tracking and voting
  motion.py           the motion check
  kinematics.py       Kalman filter, flight straightness, time to reach the blades
  risk.py             risk score and the five-check explanation
  turbine.py          turbine simulation and serial output
  pipeline.py         ties each frame's steps together and writes the CSV
  dashboard.py        the on-screen display
training/             dataset preparation, training, watchdog, tests and experiments
models/               model definition (trained weights are not in git)
tests/                unit tests
```

## Licensing

This project's own code is MIT licensed (see `LICENSE`). It depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, so closed-source commercial use needs an Ultralytics commercial license. Check each dataset's terms before using it commercially.

## Credits

Built by the JNCO team, based on an earlier student project. Parts of the code were written with help from Claude (Anthropic).
