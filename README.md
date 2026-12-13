# Offline 360 CV

A Python and OpenCV baseline for detecting and tracking small moving objects in panoramic recordings. It processes an input video and writes an annotated copy and frame-by-frame tracks with object IDs.

The detector combines an adaptive background model with motion and color cues. The tracker associates detections across frames and filters out near-static tracks, such as reflections or features that persist on stationary gates.

## Run

From the repository root, with a local `.mov` or `.mp4` recording:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_inference.py --video /path/to/recording.mp4 --output-dir outputs
```

- `outputs/*_annotated.mp4` contains the video overlay with bounding boxes and track IDs.
- `outputs/*_tracks.json` contains the frame-by-frame tracks.

Tune the detector and tracker in [`configs/inference.yaml`](configs/inference.yaml). The CLI also accepts `--background-alpha` to adjust the adaptation rate and `--use-cone-filter` or `--disable-cone-filter` to override the tracker’s predicted-position filter.

## Code

- [`src/detector.py`](src/detector.py) combines the input cues and applies non-maximum suppression.
- [`src/tracker.py`](src/tracker.py) associates detections using overlap and center distance.
- [`src/postprocess.py`](src/postprocess.py) filters tracks that show little motion.
- [`scripts/run_inference.py`](scripts/run_inference.py) connects the detector, tracker and exporters.

This is an offline baseline. Motion blur, large lighting changes and crossings between nearby objects can affect the output.
