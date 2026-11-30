# Altamont Pass Bird Monitor

A camera system that watches the sky around a wind turbine, spots eagles, predicts whether they will fly into the blades, and slows the turbine down in time.

Golden eagles are regularly killed by turbine blades at Altamont Pass in California. Stopping turbines every time any bird appears wastes a lot of power, so this project tries to slow a turbine only when a protected bird is actually heading for it.

## How it works

Every video frame goes through five steps:

1. **Find the bird.** A YOLOv8 model trained on bird photos looks for birds and labels each one as *Eagle*, *Vulture*, *Raven / Hawk* or *Other bird*. To save time it runs every 5th frame, and a lightweight tracker follows the bird in between.
2. **Settle on a species.** Each look at the bird adds a vote. The label shown is the one with the most votes, so it doesn't flicker between species. A bird that might be an eagle (a hawk or vulture lookalike) is treated as protected until it has been seen 3 times.
3. **Work out where it's going.** A Kalman filter smooths the bird's position and estimates its speed and direction.
4. **Decide if it's a threat.** The turbine slows only when all four of these are true:
   - it is a protected species
   - its path crosses the blades
   - it will get there within 15 seconds
   - it is flying fairly straight, not circling

   A bird already inside the blade area always counts as a threat.
5. **Slow the turbine.** The blades turn edge-on to the wind ("feathering"), and stay that way for at least 5 seconds after the last threat. The turbine is simulated, but the blade angle can also be sent to a microcontroller over a serial cable.

## Quick start

Requires Python 3.9 or newer.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The trained model `models/raptors.pt` is not stored in git (model files are too large). Copy it into `models/` from the team's shared storage, or train your own (see [Training](#training)).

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
- **Why this decision:** the four checks above, ticked when true. All four ticked means the turbine slows.
- **Turbine:** a live rotor icon, rotor speed and blade angle (0° catches the wind, 90° is feathered).

## Results so far

The model was tested on 699 held-out photos from the NABirds dataset that it never saw during training.

| Class | Test photos | Precision | Recall | AP50 |
|---|---|---|---|---|
| Eagle | 42 | 0.80 | 0.87 | 0.90 |
| Vulture | 27 | 0.48 | 0.71 | 0.68 |
| Raven / Hawk | 164 | 0.76 | 0.84 | 0.87 |
| Other bird | 466 | 0.91 | 0.95 | 0.98 |
| **All** | **699** | **0.74** | **0.84** | **0.86** |

Precision is how often a call is right. Recall is how many real birds it finds. AP50 combines the two.

The full charts (confusion matrix, precision-recall curves, sample predictions) are in `experiments/results/test_eval/`.

**Limits of these numbers:**

- They come from close-up photos, not turbine footage. The system has not yet been tested on real distant birds near turbines.
- There were only 42 test eagles, so the eagle score could be several points off.
- Distances are measured in screen pixels from one camera, so the system has no real sense of depth.
- The turbine's slowdown is a simple simulation, not real turbine data.

## Training

Training uses the [NABirds](https://dl.allaboutbirds.org/nabirds) dataset, which you need to download separately.

1. Turn NABirds into a 4-class dataset:

   ```bash
   .venv/bin/python training/prepare_nabirds.py /path/to/nabirds
   ```

2. Train the model. This took about 11 hours on an M4 MacBook:

   ```bash
   .venv/bin/python training/train.py --epochs 50
   ```

3. Score it on the held-out test photos:

   ```bash
   .venv/bin/python training/evaluate.py
   ```

4. Choose a confidence cutoff for each class:

   ```bash
   .venv/bin/python -m training.tune_thresholds
   ```

   Copy the printed `CLASS_CONFIDENCE` line into `altamont/config.py`.

## Other tools

| Command | What it does |
|---|---|
| `.venv/bin/python benchmark.py video.mp4` | Measures speed for different settings and simulates turbine braking |
| `.venv/bin/python plot_telemetry.py experiments/results/<file>.csv` | Plots blade angle, rotor speed, flight path straightness and time to reach the blades from a saved run |
| `.venv/bin/python -m unittest discover -s tests -t .` | Runs the tests |

Each run saves a CSV of every frame to `experiments/results/`.

## Project layout

```
main.py               runs the monitor
benchmark.py          speed test and braking simulation
plot_telemetry.py     charts from a saved run
altamont/
  config.py           all settings: thresholds, turbine position, species classes
  detection.py        bird detection, tracking and species voting
  kinematics.py       Kalman filter, flight straightness, time to reach the blades
  risk.py             risk score and the four-check explanation
  turbine.py          turbine simulation and serial output
  pipeline.py         ties each frame's steps together and writes the CSV
  dashboard.py        the on-screen display
training/             dataset preparation, training, evaluation, cutoff tuning
models/               model definition (trained weights are not in git)
tests/                unit tests
```

## Licensing

This project's own code is MIT licensed (see `LICENSE`). It depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0, so closed-source commercial use needs an Ultralytics commercial license. Check each dataset's terms before using it commercially.

## Credits

Built by the JNCO team, based on an earlier student project. Parts of the code were written with help from Claude (Anthropic).
