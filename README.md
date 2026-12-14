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

## Files

- `main.py` — starts the app, reads video/demo frames, and saves CSV logs
- `frontend.py` — draws the dashboard, turbine view, flight trails, and heatmap
- `backend.py` — tracks bird paths, predicts time to the blades, and simulates blade slowdown
- `model.py` — runs YOLO bird detection, species classification, and motion filtering
- `config.py` — settings like frame size, thresholds, and turbine coordinates
- `test.py` — checks that zoomed views cover separate moving objects without counting a bird twice

## Notes

- Automatically loads your trained two-stage **YOLOv11** bird detector (`models/bird_detector.pt`) and species classifier (`models/species_classifier.pt`) when present, falling back to `yolo11n.pt`. Pass `--model path/to/weights.pt` to use another model.
- The turbine slowdown is simulated unless you pass `--serial /dev/ttyUSB0` for an Arduino/ESP32 controller.
- Run with `--headless` to save a screenshot or CSV without opening a window.
- Use `--tiles` to zoom in on motion. Run `python -m unittest discover` for offline checks. [Results and limitations](ROADMAP.md).
