# Reference Prototypes

Minimal, standalone Python reference scripts illustrating the two tag layers used in modern VLM-driven robotic manipulation:

1. **`detect_fiducial_tags.py`** — Physical fiducial marker detection (OpenCV ArUco) + 6-DoF pose estimation (`SOLVEPNP_IPPE_SQUARE`) exporting a machine-readable JSON tag registry (`F#`) ready to anchor robot frames or pass into a VLM prompt.
2. **`som_visual_prompt_overlay.py`** — Virtual visual-tag annotator (Set-of-Mark style) that overlays distinct fixture badges (`F#`) and candidate object badges (`O#`) onto an RGB workspace image and writes the corresponding pixel/mask registry JSON for VLM grounding.

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 1. Physical Fiducial Detection & 6-DoF Pose Registry

Run the self-contained demo (synthesizes a tabletop image with calibrated ArUco tags, detects them, computes 6-DoF poses via `SOLVEPNP_IPPE_SQUARE`, and writes an annotated image + JSON registry):

```bash
python3 detect_fiducial_tags.py --demo --output-dir outputs/aruco_demo
```

Run on a real camera frame with your measured tag edge length (in meters) and camera intrinsics YAML/JSON:

```bash
python3 detect_fiducial_tags.py \
  --image path/to/workspace.png \
  --dict DICT_5X5_100 \
  --tag-size-m 0.050 \
  --intrinsics path/to/camera_intrinsics.json \
  --output-dir outputs/real_run
```

---

## 2. Set-of-Mark (SoM) Dual-Tag Visual Prompt Overlay

Run the self-contained demo (renders a synthetic industrial workspace with physical fixture tags `F1..F2` and segmented part candidates `O1..O3`, producing a VLM-ready annotated PNG + JSON registry):

```bash
python3 som_visual_prompt_overlay.py --demo --output-dir outputs/som_demo
```

Run on your own workspace image + detections JSON:

```bash
python3 som_visual_prompt_overlay.py \
  --image path/to/workspace.png \
  --detections path/to/detections.json \
  --output-dir outputs/som_real
```
