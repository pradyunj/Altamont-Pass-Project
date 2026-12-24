# Altamont Pass Project

A camera-based bird tracker for wind turbines at Altamont Pass. It detects birds, tracks where they're flying, and simulates slowing the turbine when a projected path crosses the blade area.

## How to run it

```bash
pip install -r requirements.txt
python main.py demo
```

You can also run it on a video file or your webcam:

```bash
python main.py eagle_flying.mp4
python main.py webcam
```

If you want to click where the turbine is on your own video:

```bash
python main.py your_video.mp4 --pick-turbine
```

The monitor fits each video inside a 1280 × 720 analysis frame without
stretching it. For a 4:3 source, the picture starts at x = 160. If you
previously measured a rotor on stretched footage, pick the hub and tip
again. The three values passed to `--turbine` use the fitted frame's
coordinates. Use a fixed view and a front-facing rotor for this circular
approximation. The display shows a 2D projection and a simulated response.

Each video run creates a timestamped telemetry CSV under `output/`.
Pass `--log output/flight-01.csv` to name it yourself. If a file already
uses that name, the run stops and leaves the original recording intact.

### Controls
- **H** — switch view (overlay, terrain, camera)
- **Space** — pause / resume
- **R** — clear heatmap
- **Q** — quit

## Measure forecast timing on a local video

Use a trusted single-class bird detector and a constant-frame-rate file.
This offline mode has no camera, serial or turbine connection.

```bash
mkdir -p output
python research.py --paced sample.mp4 --weights models/bird_detector.pt --policy latest --size 512 --frames 125 --render output/flight.mp4 > output/replay.json
```

- `latest` processes the newest frame due when the worker becomes available.
  `alternate` keeps every second frame and `fifo` processes every frame.
- The default tracker is `--association hybrid`. For a close-up you can try
  `--association overlap`. It recovers large overlapping boxes when wing
  movement breaks the center-based match. This experimental option can
  confuse two birds that pass close together. It does not identify species.
- Two more options are available for offline experiments. `--association
  fast-start` links an isolated unmatched pair across adjacent frames up
  to 100 pixels apart if their longest sides differ by at most a factor
  of two. The radius assumes 1280 × 720 video at 25 fps. It can join
  unrelated birds. `--association weak` admits scores above 0.05 only
  after strong matching, on a track with two prior observations and a
  strong detection within two frames. Weaker boxes can add clutter.
- `timeline` contains processed frame numbers (starting at zero), completion
  lag in milliseconds and track IDs. A missing frame was skipped. An empty
  track list means no birds were retained on that processed frame.
  `confidence` is the detector cutoff and `new_track_confidence` is the
  cutoff to start a track. Both are strict lower bounds.
- Each `xywh` uses the original video's pixel coordinates. When five recent
  observations support a fit, `forecast_xy` predicts the center five frame
  periods ahead. A nonpositive `remaining_ms` means the prediction arrived
  too late. A timely result can still be inaccurate.
- Lag includes waiting in the queue, decode, detection, box merging, tracking
  and forecasting. Loading, warmup, display and writing the file are excluded.
  Predictions are in the image plane. They cannot establish physical distance.
- Optional `--render` saves a new silent MP4 after timing. Each video frame
  shows only the latest result already delivered by that time. Cyan marks
  the last measurement and gold the forecast five frames from its source.
  The sidebar follows the highest-scoring detection. Time to target counts
  down on the video clock. Results disappear at their deadline or when a
  newer detection pass finds no birds. Use a fresh MP4 path on each run.

## Files

- `main.py` — starts the app, reads video/demo frames, and saves CSV logs
- `frontend.py` — draws the dashboard, turbine view, flight trails, and heatmap
- `backend.py` — tracks bird paths, predicts time to the blades, and simulates blade slowdown
- `model.py` — runs YOLO bird detection, species classification, and motion filtering
- `config.py` — settings like frame size, thresholds, and turbine coordinates
- `research.py` — offline replays, forecast experiments and warning evaluation
- `test.py` — regression checks for detection, tracking, forecasts, timing and warnings

## Notes

- Automatically loads your trained two-stage **YOLOv11** bird detector (`models/bird_detector.pt`) and species classifier (`models/species_classifier.pt`) when present, falling back to `yolo11n.pt`. Pass `--model path/to/weights.pt` to use another model.
- The turbine slowdown is simulated unless you pass `--serial /dev/ttyUSB0` for an Arduino/ESP32 controller.
- Run with `--headless` to save a screenshot or CSV without opening a window.
- Use `--tiles` to zoom in on motion. Run `make check` (or `python -m unittest discover`) for offline checks. [Results and limitations](ROADMAP.md).
