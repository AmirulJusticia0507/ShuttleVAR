"""Player segmentation, pose estimation, and ByteTrack multi-object tracking"""

import cv2
import numpy as np
from ultralytics import YOLO

# Class names for YOLO11 segmentation
CLASS_NAMES = {
    "person": 0,
    "racket": None,  # Will be detected as part of person segmentation
}


_HOG = None
_HOG_UNAVAILABLE = False
_BODY_CASCADE = None
_BODY_CASCADE_UNAVAILABLE = False


def _get_hog_detector():
    global _HOG, _HOG_UNAVAILABLE
    if _HOG_UNAVAILABLE:
        return None
    if _HOG is None:
        try:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            _HOG = hog
        except Exception:
            _HOG_UNAVAILABLE = True
            return None
    return _HOG


def _get_body_cascade():
    global _BODY_CASCADE, _BODY_CASCADE_UNAVAILABLE
    if _BODY_CASCADE_UNAVAILABLE:
        return None
    if _BODY_CASCADE is None:
        try:
            cascade_path = None
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                cascade_path = cv2.data.haarcascades + "haarcascade_fullbody.xml"
            if not cascade_path:
                _BODY_CASCADE_UNAVAILABLE = True
                return None
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                _BODY_CASCADE_UNAVAILABLE = True
                return None
            _BODY_CASCADE = cascade
        except Exception:
            _BODY_CASCADE_UNAVAILABLE = True
            return None
    return _BODY_CASCADE


def detect_players_hog(frame, conf=0.25):
    """Fallback people detector using OpenCV HOG (no ML model weights required)."""
    if frame is None or frame.size == 0:
        return []

    hog = _get_hog_detector()
    if hog is None:
        return detect_players_haar(frame, conf=conf)

    # Resize for speed/stability
    scale = 1.0
    proc = frame
    if frame.shape[1] > 960:
        scale = 960 / frame.shape[1]
        proc = cv2.resize(frame, (960, int(frame.shape[0] * scale)))

    rects, weights = hog.detectMultiScale(proc, winStride=(8, 8), padding=(8, 8), scale=1.05)
    players = []
    for (x, y, w, h), weight in zip(rects, weights):
        score = float(weight)
        # HOG weights can be >1; normalize loosely
        norm_conf = max(0.0, min(0.99, 0.4 + (score / 3.0)))
        if norm_conf < conf:
            continue
        if scale != 1.0:
            x = int(x / scale); y = int(y / scale); w = int(w / scale); h = int(h / scale)
        players.append({
            "bbox": [float(x), float(y), float(x + w), float(y + h)],
            "confidence": norm_conf,
            "mask": None,
            "keypoints": None,
        })
    return players


def detect_players_haar(frame, conf=0.25):
    """Fallback people detector using Haar cascade (if available)."""
    if frame is None or frame.size == 0:
        return []
    cascade = _get_body_cascade()
    if cascade is None:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    rects = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(40, 80))
    players = []
    for (x, y, w, h) in rects:
        players.append({
            "bbox": [float(x), float(y), float(x + w), float(y + h)],
            "confidence": max(conf, 0.5),
            "mask": None,
            "keypoints": None,
        })
    return players


def detect_players(frame, model=None, conf=0.25):
    """
    Detect players in frame using YOLO11-Seg/Pose.

    Args:
        frame: Input image frame
        model: YOLO11-Pose or YOLO11-Seg model (optional)
        conf: Confidence threshold

    Returns:
        List of dicts with bbox, mask, and keypoints for each player
    """
    if frame is None:
        return []

    # Fallback when no model is available
    if model is None:
        return detect_players_hog(frame, conf=conf)

    results = model(frame, conf=conf, verbose=False)

    players = []
    for result in results:
        boxes = result.boxes
        masks = result.masks
        
        for i, box in enumerate(boxes):
            if int(box.cls[0]) == CLASS_NAMES["person"]:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                
                # Extract mask if available
                mask = None
                if masks is not None:
                    mask_data = masks.data[i].cpu().numpy()
                    mask = mask_data > 0.5
                
                # Extract pose keypoints if using YOLO11-Pose
                keypoints = None
                if hasattr(result, 'keypoints') and result.keypoints is not None:
                    kpt_data = result.keypoints.data[i].cpu().numpy()
                    keypoints = kpt_data
                
                players.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "mask": mask,
                    "keypoints": keypoints,
                })
    
    return players


def byte_track_update(trackers, player_detections):
    """
    Update ByteTrack with new detections.
    
    Args:
        trackers: ByteTrack tracker instance
        player_detections: List of player dicts from detect_players
    
    Returns:
        Updated tracker with tracked player IDs
    """
    # Convert detections to ByteTrack format
    dets = []
    for det in player_detections:
        x1, y1, x2, y2 = det["bbox"]
        dets.append([x1, y1, x2 - x1, y2 - y1, det["confidence"]])
    
    if dets:
        dets = np.array(dets)
        tracked = trackers.update(dets)
    else:
        tracked = np.array([]).reshape(0, 5)
    
    return tracked