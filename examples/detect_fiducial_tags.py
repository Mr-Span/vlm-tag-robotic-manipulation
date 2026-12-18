#!/usr/bin/env python3
"""Physical fiducial tag (ArUco) 6-DoF pose extractor for VLM-grounded manipulation."""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ARUCO_DICTS = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}


def load_intrinsics(path: Path | None, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if path is None:
        focal = float(max(width, height))
        camera_matrix = np.array(
            [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        return camera_matrix, dist_coeffs

    data = json.loads(path.read_text(encoding="utf-8"))
    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
    dist_coeffs = np.array(data.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)
    return camera_matrix, dist_coeffs


def make_demo_scene(aruco_dict: Any) -> np.ndarray:
    canvas = np.full((720, 1280, 3), 235, dtype=np.uint8)
    cv2.rectangle(canvas, (80, 80), (1200, 640), (205, 210, 215), -1)
    cv2.rectangle(canvas, (80, 80), (1200, 640), (120, 125, 130), 2)

    placements = [
        (10, 200, 180, 160, "Tray A"),
        (11, 860, 180, 160, "Assembly Fixture"),
        (12, 540, 410, 140, "QA Reject Bin"),
    ]
    for marker_id, x, y, size, label in placements:
        if hasattr(cv2.aruco, "generateImageMarker"):
            tag = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size)
        else:
            tag = cv2.aruco.drawMarker(aruco_dict, marker_id, size)
        tag_bgr = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
        # Quiet zone must be >= 1.5-2 bit widths for adaptive thresholding.
        pad = max(36, size // 4)
        cv2.rectangle(canvas, (x - pad, y - pad), (x + size + pad, y + size + pad), (255, 255, 255), -1)
        canvas[y : y + size, x : x + size] = tag_bgr
        cv2.putText(
            canvas,
            f"{label} (ID {marker_id})",
            (x - pad, y + size + pad + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )
    return canvas


def detect_markers(image: np.ndarray, aruco_dict: Any) -> tuple[list[np.ndarray], np.ndarray | None]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        corners, ids, _ = detector.detectMarkers(gray)
    else:
        params = cv2.aruco.DetectorParameters_create()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    return list(corners), ids


def estimate_tag_poses(
    image: np.ndarray,
    corners: list[np.ndarray],
    ids: np.ndarray | None,
    tag_size_m: float,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    annotated = image.copy()
    registry: list[dict[str, Any]] = []
    if ids is None or len(ids) == 0:
        return annotated, registry

    half = tag_size_m / 2.0
    object_points = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )

    order = np.argsort(ids.flatten())
    for idx_pos, idx in enumerate(order, start=1):
        marker_id = int(ids[idx][0])
        img_pts = corners[idx].reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            img_pts,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok:
            continue

        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
        reproj_err = float(np.mean(np.linalg.norm(projected.reshape(4, 2) - img_pts, axis=1)))
        rot_mat, _ = cv2.Rodrigues(rvec)
        center_px = img_pts.mean(axis=0)
        vlm_tag = f"F{idx_pos}"

        cv2.polylines(annotated, [img_pts.astype(np.int32)], True, (220, 110, 20), 3)
        cv2.drawFrameAxes(annotated, camera_matrix, dist_coeffs, rvec, tvec, tag_size_m * 0.6, 2)
        badge_x, badge_y = int(center_px[0]) - 24, int(center_px[1]) - 14
        cv2.rectangle(annotated, (badge_x, badge_y), (badge_x + 56, badge_y + 30), (180, 90, 10), -1)
        cv2.putText(
            annotated,
            vlm_tag,
            (badge_x + 10, badge_y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        registry.append(
            {
                "vlm_tag": vlm_tag,
                "fiducial_id": marker_id,
                "tag_size_m": tag_size_m,
                "center_px": [round(float(center_px[0]), 2), round(float(center_px[1]), 2)],
                "t_cam_tag_m": [round(float(v), 5) for v in tvec.flatten()],
                "rvec_cam_tag_rad": [round(float(v), 5) for v in rvec.flatten()],
                "rotation_matrix": [[round(float(c), 5) for c in row] for row in rot_mat],
                "reprojection_error_px": round(reproj_err, 4),
            }
        )

    return annotated, registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect fiducial tags and export 6-DoF poses for VLM grounding.")
    parser.add_argument("--image", type=Path, help="Input RGB image path.")
    parser.add_argument("--demo", action="store_true", help="Synthesize a demo tabletop image with ArUco tags.")
    parser.add_argument("--dict", dest="dict_name", default="DICT_5X5_100", choices=sorted(ARUCO_DICTS))
    parser.add_argument("--tag-size-m", type=float, default=0.050, help="Measured black-square edge length in meters.")
    parser.add_argument("--intrinsics", type=Path, default=None, help="Optional JSON file with camera_matrix & dist_coeffs.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/aruco_demo"))
    args = parser.parse_args()

    if not args.demo and args.image is None:
        parser.error("Provide either --demo or --image <path>.")

    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICTS[args.dict_name])
    image = make_demo_scene(aruco_dict) if args.demo else cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    camera_matrix, dist_coeffs = load_intrinsics(args.intrinsics, image.shape[1], image.shape[0])
    corners, ids = detect_markers(image, aruco_dict)
    annotated, registry = estimate_tag_poses(image, corners, ids, args.tag_size_m, camera_matrix, dist_coeffs)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_img = args.output_dir / "annotated_fiducials.png"
    out_json = args.output_dir / "fiducial_registry.json"
    cv2.imwrite(str(out_img), annotated)
    out_json.write_text(json.dumps({"dictionary": args.dict_name, "tags": registry}, indent=2), encoding="utf-8")
    print(f"Detected {len(registry)} fiducial tag(s) -> {out_img} and {out_json}")


if __name__ == "__main__":
    main()
