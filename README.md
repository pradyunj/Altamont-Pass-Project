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
python research.py --paced sample.mp4 --weights models/bird_detector.pt --policy latest --size 640 --frames 125 > output/replay.json
```

- `latest` processes the newest frame due when the worker becomes available.
  `alternate` keeps every second frame and `fifo` processes every frame.
- `timeline` contains processed frame numbers (starting at zero), completion
  lag in milliseconds and track IDs. A missing frame was skipped. An empty
  track list means the detector returned no birds on that processed frame.
- Each `xywh` uses the original video's pixel coordinates. When five recent
  observations support a fit, `forecast_xy` predicts the center five frame
  periods ahead. A nonpositive `remaining_ms` means the prediction arrived
  too late. A timely result can still be inaccurate.
- Lag includes waiting in the queue, decode, detection, box merging, tracking
  and forecasting. Loading, warmup, display and writing the file are excluded.
  Predictions are in the image plane. They cannot establish physical distance.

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
- Use `--tiles` to zoom in on motion. Run `python -m unittest discover` for offline checks. [Results and limitations](ROADMAP.md).
