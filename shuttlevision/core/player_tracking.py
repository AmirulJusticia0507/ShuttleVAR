"""Player segmentation, pose estimation, and ByteTrack multi-object tracking"""

import cv2
import numpy as np
from ultralytics import YOLO

# Class names for YOLO11 segmentation
CLASS_NAMES = {
    "person": 0,
    "racket": None,  # Will be detected as part of person segmentation
}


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
    if frame is None or model is None:
        return []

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