"""Vehicle counting application built on Ultralytics YOLO tracking.

This module extends the upstream Ultralytics tracking example with:
- vehicle-only filtering (COCO classes 2, 3, 5 and 7);
- a configurable virtual counting line;
- direction-aware crossing events;
- annotated video, CSV event log and JSON metrics export.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

VEHICLE_CLASS_IDS = [2, 3, 5, 7]
CLASS_DISPLAY_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
COLORS = {
    2: (72, 201, 176),
    3: (241, 196, 15),
    5: (52, 152, 219),
    7: (231, 76, 60),
}


@dataclass
class CrossingEvent:
    """One line-crossing event emitted for a tracked vehicle."""

    frame_index: int
    time_sec: float
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    direction: str
    cross_x: float
    cross_y: float


def _segment_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> tuple[float, float] | None:
    """Return the intersection of two finite 2-D segments, if one exists."""

    rx = p2[0] - p1[0]
    ry = p2[1] - p1[1]
    sx = q2[0] - q1[0]
    sy = q2[1] - q1[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-9:
        return None

    qpx = q1[0] - p1[0]
    qpy = q1[1] - p1[1]
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
        return p1[0] + t * rx, p1[1] + t * ry
    return None


def _resolve_line(
    width: int,
    height: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Convert normalized line coordinates to clipped pixel coordinates."""

    def to_pixel_x(value: float) -> int:
        return int(round(value * width)) if 0 <= value <= 1 else int(round(value))

    def to_pixel_y(value: float) -> int:
        return int(round(value * height)) if 0 <= value <= 1 else int(round(value))

    left = (max(0, min(width - 1, to_pixel_x(x1))), max(0, min(height - 1, to_pixel_y(y1))))
    right = (max(0, min(width - 1, to_pixel_x(x2))), max(0, min(height - 1, to_pixel_y(y2))))
    return left, right


def _draw_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float = 0.58,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    """Draw readable text with a dark translucent backing rectangle."""

    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    top = max(0, y - th - baseline - 4)
    cv2.rectangle(frame, (max(0, x - 4), top), (min(frame.shape[1] - 1, x + tw + 4), y + baseline), (18, 25, 32), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_vehicle_box(
    frame: np.ndarray,
    box: np.ndarray,
    track_id: int,
    class_id: int,
    confidence: float,
) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
    color = COLORS.get(class_id, (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID {track_id} | {CLASS_DISPLAY_NAMES.get(class_id, str(class_id))} {confidence:.2f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(label, font, 0.5, 1)
    label_top = max(0, y1 - th - baseline - 7)
    cv2.rectangle(frame, (x1, label_top), (x1 + tw + 8, y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, y1 - 5), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_status_panel(
    frame: np.ndarray,
    total_count: int,
    class_counts: dict[str, int],
    current_frame: int,
    fps: float,
    line_color: tuple[int, int, int] = (0, 220, 255),
) -> None:
    """Draw the semi-transparent statistics panel and counting line."""

    overlay = frame.copy()
    panel_w = min(390, frame.shape[1] - 24)
    cv2.rectangle(overlay, (12, 12), (12 + panel_w, 172), (12, 19, 26), -1)
    frame[:] = cv2.addWeighted(overlay, 0.82, frame, 0.18, 0)

    _draw_text(frame, "VEHICLE CROSSING COUNTER", (28, 42), 0.6, (255, 255, 255), 2)
    _draw_text(frame, f"Total: {total_count}", (28, 78), 0.72, (0, 255, 180), 2)
    _draw_text(
        frame,
        "car {:d}   motorcycle {:d}   bus {:d}   truck {:d}".format(
            class_counts.get("car", 0),
            class_counts.get("motorcycle", 0),
            class_counts.get("bus", 0),
            class_counts.get("truck", 0),
        ),
        (28, 112),
        0.46,
        (220, 230, 238),
        1,
    )
    _draw_text(frame, f"Frame {current_frame} | Pipeline FPS {fps:.1f}", (28, 148), 0.48, (160, 185, 200), 1)
    _draw_text(frame, "Crossing line", (max(15, frame.shape[1] - 150), 30), 0.5, line_color, 1)


def _write_csv(path: Path, events: list[CrossingEvent]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(events[0]).keys()) if events else [
            "frame_index", "time_sec", "track_id", "class_id", "class_name",
            "confidence", "direction", "cross_x", "cross_y",
        ])
        writer.writeheader()
        for event in events:
            writer.writerow(asdict(event))


def _write_metrics(path: Path, metrics: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)


def _video_metadata(source: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        return {}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": round(frame_count / fps, 3) if fps else None,
    }


def process_video(
    source: str | Path,
    model_path: str = "yolo11n.pt",
    output_path: str | Path = "demo/vehicle_counting_demo.mp4",
    csv_path: str | Path = "demo/crossing_events.csv",
    metrics_path: str | Path = "demo/metrics.json",
    line: tuple[float, float, float, float] = (0.05, 0.62, 0.95, 0.62),
    confidence: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
    tracker: str = "botsort.yaml",
    device: str | None = None,
    max_frames: int = 0,
    show: bool = False,
) -> dict[str, Any]:
    """Process a video or image source and save annotated output and statistics."""

    from ultralytics import YOLO

    source_text = str(source)
    source_meta = _video_metadata(source_text)
    output_path = Path(output_path)
    csv_path = Path(csv_path)
    metrics_path = Path(metrics_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)
    started = time.perf_counter()
    events: list[CrossingEvent] = []
    previous_centers: dict[int, tuple[float, float]] = {}
    last_crossing_frame: dict[int, int] = {}
    class_counts = {name: 0 for name in CLASS_DISPLAY_NAMES.values()}
    seen_tracks: set[int] = set()
    inference_times: list[float] = []
    processed_frames = 0
    detection_total = 0
    writer = None
    source_fps = source_meta.get("fps") or 30.0

    # Ultralytics accepts a path or a stream. Stream mode avoids loading all
    # result objects into memory for long videos.
    results = model.track(
        source=source_text,
        stream=True,
        persist=True,
        tracker=tracker,
        conf=confidence,
        iou=iou,
        imgsz=imgsz,
        classes=VEHICLE_CLASS_IDS,
        device=device,
        verbose=False,
    )

    try:
        for frame_index, result in enumerate(results):
            if max_frames and frame_index >= max_frames:
                break
            processed_frames += 1
            frame = result.orig_img.copy()
            height, width = frame.shape[:2]
            line_left, line_right = _resolve_line(width, height, *line)
            cv2.line(frame, line_left, line_right, (0, 220, 255), 3, cv2.LINE_AA)
            cv2.circle(frame, line_left, 6, (0, 220, 255), -1)
            cv2.circle(frame, line_right, 6, (0, 220, 255), -1)

            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                ids = boxes.id.int().cpu().tolist()
                xyxy = boxes.xyxy.cpu().numpy()
                class_ids = boxes.cls.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                detection_total += len(ids)
                seen_tracks.update(int(track_id) for track_id in ids)

                for box, track_id, class_id, score in zip(xyxy, ids, class_ids, confidences):
                    track_id = int(track_id)
                    class_id = int(class_id)
                    center = ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)
                    _draw_vehicle_box(frame, box, track_id, class_id, float(score))

                    previous = previous_centers.get(track_id)
                    if previous is not None:
                        crossing = _segment_intersection(previous, center, line_left, line_right)
                        cooldown_ok = frame_index - last_crossing_frame.get(track_id, -10_000) >= 8
                        if crossing is not None and cooldown_ok:
                            dy = center[1] - previous[1]
                            direction = "down" if dy > 0 else "up" if dy < 0 else "other"
                            class_name = CLASS_DISPLAY_NAMES.get(class_id, result.names.get(class_id, str(class_id)))
                            events.append(CrossingEvent(
                                frame_index=frame_index,
                                time_sec=round(frame_index / source_fps, 3),
                                track_id=track_id,
                                class_id=class_id,
                                class_name=str(class_name),
                                confidence=round(float(score), 5),
                                direction=direction,
                                cross_x=round(float(crossing[0]), 2),
                                cross_y=round(float(crossing[1]), 2),
                            ))
                            class_counts[str(class_name)] = class_counts.get(str(class_name), 0) + 1
                            last_crossing_frame[track_id] = frame_index
                    previous_centers[track_id] = center

            if hasattr(result, "speed") and isinstance(result.speed, dict):
                inference_times.append(float(result.speed.get("inference", 0.0)))

            elapsed = time.perf_counter() - started
            pipeline_fps = processed_frames / elapsed if elapsed > 0 else 0.0
            _draw_status_panel(frame, len(events), class_counts, frame_index, pipeline_fps)

            if writer is None:
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open video writer: {output_path}")
            writer.write(frame)
            if show:
                cv2.imshow("Vehicle Crossing Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    per_class: dict[str, int] = {}
    for event in events:
        per_class[event.class_name] = per_class.get(event.class_name, 0) + 1
    direction_counts: dict[str, int] = {}
    for event in events:
        direction_counts[event.direction] = direction_counts.get(event.direction, 0) + 1

    metrics = {
        "project": "YOLO Vehicle Crossing Counter",
        "upstream": "https://github.com/ultralytics/ultralytics",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": source_text,
        "source_metadata": source_meta,
        "model": model_path,
        "tracker": tracker,
        "line": {
            "coordinates_normalized": list(line),
            "orientation": "horizontal" if abs(line[1] - line[3]) < 1e-9 else "custom",
        },
        "parameters": {
            "confidence": confidence,
            "iou": iou,
            "imgsz": imgsz,
            "device": device or "auto",
            "max_frames": max_frames,
        },
        "processed_frames": processed_frames,
        "elapsed_sec": round(elapsed, 3),
        "pipeline_fps": round(processed_frames / elapsed, 3) if elapsed else 0.0,
        "mean_inference_ms": round(float(np.mean(inference_times)), 3) if inference_times else None,
        "detection_total": detection_total,
        "unique_vehicles_seen": len(seen_tracks),
        "crossing_events": len(events),
        "direction_counts": direction_counts,
        "class_counts": per_class,
        "output_video": str(output_path),
        "csv": str(csv_path),
    }

    _write_csv(csv_path, events)
    _write_metrics(metrics_path, metrics)
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO vehicle detection, tracking and line-crossing counting.")
    parser.add_argument("--source", required=True, help="Video or image path.")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model path.")
    parser.add_argument("--output", default="demo/vehicle_counting_demo.mp4", help="Annotated output video.")
    parser.add_argument("--csv", default="demo/crossing_events.csv", help="Crossing event CSV path.")
    parser.add_argument("--metrics", default="demo/metrics.json", help="Metrics JSON path.")
    parser.add_argument("--line-x1", type=float, default=0.05, help="Line start x, normalized or pixel.")
    parser.add_argument("--line-y1", type=float, default=0.62, help="Line start y, normalized or pixel.")
    parser.add_argument("--line-x2", type=float, default=0.95, help="Line end x, normalized or pixel.")
    parser.add_argument("--line-y2", type=float, default=0.62, help="Line end y, normalized or pixel.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--tracker", default="botsort.yaml", help="Ultralytics tracker configuration.")
    parser.add_argument("--device", default=None, help="Device, for example cpu, 0 or cuda:0.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames; 0 means all frames.")
    parser.add_argument("--show", action="store_true", help="Display the annotated stream in an OpenCV window.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    metrics = process_video(
        source=args.source,
        model_path=args.model,
        output_path=args.output,
        csv_path=args.csv,
        metrics_path=args.metrics,
        line=(args.line_x1, args.line_y1, args.line_x2, args.line_y2),
        confidence=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        tracker=args.tracker,
        device=args.device,
        max_frames=args.max_frames,
        show=args.show,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
