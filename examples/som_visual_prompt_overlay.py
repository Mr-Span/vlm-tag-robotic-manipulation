#!/usr/bin/env python3
"""Dual-tag Set-of-Mark (SoM) visual prompt overlay generator for VLM robotic manipulation."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def make_demo_scene() -> tuple[np.ndarray, dict[str, Any]]:
    image = np.full((720, 1280, 3), 232, dtype=np.uint8)
    cv2.rectangle(image, (70, 70), (1210, 650), (210, 214, 218), -1)

    # Fixture trays (would be anchored by AprilTag/ArUco in a real cell)
    cv2.rectangle(image, (110, 120), (540, 580), (185, 195, 205), -1)
    cv2.rectangle(image, (110, 120), (540, 580), (100, 110, 120), 2)
    cv2.rectangle(image, (740, 160), (1140, 540), (185, 205, 195), -1)
    cv2.rectangle(image, (740, 160), (1140, 540), (90, 120, 100), 2)

    # Candidate manipulable objects inside tray F1
    cv2.rectangle(image, (180, 180), (310, 280), (70, 90, 210), -1)
    cv2.circle(image, (420, 340), 55, (60, 155, 70), -1)
    cv2.rectangle(image, (210, 410), (380, 510), (130, 130, 140), -1)

    detections = {
        "fixtures": [
            {"tag": "F1", "semantic_name": "Incoming Parts Tray A", "bbox": [110, 120, 540, 580], "reachable": True},
            {"tag": "F2", "semantic_name": "Assembly Fixture Station", "bbox": [740, 160, 1140, 540], "reachable": True},
        ],
        "objects": [
            {"tag": "O1", "label_hint": "red_housing", "bbox": [180, 180, 310, 280], "approx_width_mm": 62, "reachable": True},
            {"tag": "O2", "label_hint": "green_cap", "bbox": [365, 285, 475, 395], "approx_width_mm": 54, "reachable": True},
            {"tag": "O3", "label_hint": "aluminum_bracket", "bbox": [210, 410, 380, 510], "approx_width_mm": 85, "reachable": True},
        ],
    }
    return image, detections


def draw_badge(
    image: np.ndarray,
    text: str,
    center: tuple[int, int],
    bg_bgr: tuple[int, int, int],
    border_bgr: tuple[int, int, int],
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x, pad_y = 10, 6
    x1 = max(4, center[0] - tw // 2 - pad_x)
    y1 = max(4, center[1] - th // 2 - pad_y)
    x2 = min(image.shape[1] - 4, x1 + tw + 2 * pad_x)
    y2 = min(image.shape[0] - 4, y1 + th + 2 * pad_y + baseline // 2)
    cv2.rectangle(image, (x1, y1), (x2, y2), bg_bgr, -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), border_bgr, 2)
    cv2.putText(image, text, (x1 + pad_x, y2 - pad_y - baseline // 2), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_som_overlay(image: np.ndarray, detections: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    annotated = image.copy()
    registry: dict[str, Any] = {"fixtures": [], "objects": []}

    for idx, fix in enumerate(detections.get("fixtures", []), start=1):
        tag = fix.get("tag", f"F{idx}")
        x1, y1, x2, y2 = [int(v) for v in fix["bbox"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (185, 95, 20), 3)
        draw_badge(annotated, tag, (x1 + 36, y1 + 22), (185, 95, 20), (255, 255, 255))
        registry["fixtures"].append(
            {
                "tag": tag,
                "semantic_name": fix.get("semantic_name", "fixture"),
                "bbox_px": [x1, y1, x2, y2],
                "center_px": [(x1 + x2) // 2, (y1 + y2) // 2],
                "reachable": bool(fix.get("reachable", True)),
            }
        )

    for idx, obj in enumerate(detections.get("objects", []), start=1):
        tag = obj.get("tag", f"O{idx}")
        x1, y1, x2, y2 = [int(v) for v in obj["bbox"]]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (20, 120, 235), 3)
        cv2.circle(annotated, (cx, cy), 4, (255, 255, 255), -1)
        draw_badge(annotated, tag, (cx, cy), (20, 120, 235), (255, 255, 255))
        registry["objects"].append(
            {
                "tag": tag,
                "label_hint": obj.get("label_hint", "unknown_object"),
                "bbox_px": [x1, y1, x2, y2],
                "center_px": [cx, cy],
                "approx_width_mm": obj.get("approx_width_mm"),
                "reachable": bool(obj.get("reachable", True)),
            }
        )

    return annotated, registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Render dual-tag Set-of-Mark overlays for VLM manipulation prompts.")
    parser.add_argument("--image", type=Path, help="Input RGB image path.")
    parser.add_argument("--detections", type=Path, help="JSON file with fixtures and objects bounding boxes.")
    parser.add_argument("--demo", action="store_true", help="Generate a synthetic industrial workspace demo.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/som_demo"))
    args = parser.parse_args()

    if args.demo:
        image, detections = make_demo_scene()
    else:
        if args.image is None or args.detections is None:
            parser.error("Provide --demo or both --image and --detections.")
        image = cv2.imread(str(args.image))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        detections = json.loads(args.detections.read_text(encoding="utf-8"))

    annotated, registry = render_som_overlay(image, detections)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_img = args.output_dir / "som_annotated.png"
    out_json = args.output_dir / "som_scene_registry.json"
    cv2.imwrite(str(out_img), annotated)
    out_json.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(
        f"Rendered {len(registry['fixtures'])} fixture tag(s) and {len(registry['objects'])} object tag(s) "
        f"-> {out_img} and {out_json}"
    )


if __name__ == "__main__":
    main()
