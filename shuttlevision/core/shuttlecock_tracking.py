"""Shuttlecock detection and 3D trajectory estimation"""

import cv2
import numpy as np


def detect_shuttlecock_color_based(frame, conf=0.25):
    """
    Simple color/shape-based shuttlecock fallback detector.

    This is a lightweight fallback when no trained model is available.
    It looks for small bright/white blobs in the frame.
    """
    if frame is None or frame.size == 0:
        return []

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # White/light shuttlecock mask (tuneable, conservative)
    lower_white = np.array([0, 0, 170], dtype=np.uint8)
    upper_white = np.array([180, 80, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_white, upper_white)

    # Clean up noise
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    frame_h, frame_w = frame.shape[:2]
    min_area = 8
    max_area = max(2000, (frame_h * frame_w) * 0.01)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            continue

        aspect = w / float(h)
        if aspect < 0.2 or aspect > 5.0:
            continue

        # Heuristic confidence based on brightness and compactness
        roi = frame[y:y + h, x:x + w]
        if roi.size == 0:
            continue
        brightness = float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))) / 255.0
        score = min(0.99, 0.35 + (brightness * 0.5) + min(area, 200) / 800.0)
        if score < conf:
            continue

        detections.append({
            "bbox": [float(x), float(y), float(x + w), float(y + h)],
            "confidence": float(round(score, 3)),
            "class_id": 0,
        })

    # Keep top few candidates to reduce noise
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections[:5]


def detect_shuttlecock(frame, model=None, conf=0.25):
    """
    Detect shuttlecock in frame using a model when available, otherwise a color-based fallback.

    Args:
        frame: Input image frame
        model: Ultralytics/TrackNet-style model (optional)
        conf: Confidence threshold

    Returns:
        List of dicts with bbox, confidence, class_id
    """
    if frame is None:
        return []

    # Fallback mode (no model loaded)
    if model is None:
        return detect_shuttlecock_color_based(frame, conf=conf)

    # Model mode (Ultralytics YOLO-like API)
    results = model(frame, conf=conf, verbose=False)

    detections = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue

        for box in boxes:
            cls = box.cls[0] if box.cls is not None else 0
            class_id = int(cls)
            # Class 0 is treated as shuttlecock for custom models.
            # If model has no shuttlecock-specific class mapping, keep class 0 only.
            if class_id != 0:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0]) if box.conf is not None else 0.0
            if confidence < conf:
                continue

            detections.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": confidence,
                "class_id": class_id,
            })

    return detections


def estimate_3d_trajectory(detections, court_homography, frame_rate=60):
    """
    Estimate 3D trajectory of shuttlecock using homography and frame timing.

    Args:
        detections: List of shuttlecock detections with bbox
        court_homography: 3x3 homography matrix
        frame_rate: Video FPS

    Returns:
        Trajectory list with (frame, x_m, y_m, z_estimate, speed_kmh)
    """
    trajectory = []

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det["bbox"]

        # Get center point in pixels
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        # Convert to court coordinates using homography
        court_x, court_y = pixel_to_court_coords(court_homography, center_x, center_y)

        # Estimate z (height) - simplified: use bottom of shuttlecock as floor impact
        # In full implementation, use stereo/multi-view geometry for 3D
        z_estimate = None

        # Calculate speed if we have previous position
        speed_kmh = None
        if i > 0 and trajectory:
            prev = trajectory[-1]
            dt = 1.0 / frame_rate if frame_rate else 1.0 / 60.0
            if prev["court_x"] is not None and court_x is not None and dt > 0:
                dist_m = np.sqrt((court_x - prev["court_x"]) ** 2 + (court_y - prev["court_y"]) ** 2)
                speed_mps = dist_m / dt
                speed_kmh = speed_mps * 3.6

        trajectory.append({
            "frame": i,
            "court_x": court_x,
            "court_y": court_y,
            "z_estimate": z_estimate,
            "speed_kmh": speed_kmh,
            "confidence": det.get("confidence"),
        })

    return trajectory


def pixel_to_court_coords(H, pixel_x, pixel_y):
    """Convert pixel coordinates to court coordinates using homography."""
    pt = np.array([[[pixel_x, pixel_y]]], dtype=np.float32)
    court_pt = cv2.perspectiveTransform(pt, H)[0][0]
    return float(court_pt[0]), float(court_pt[1])
