"""Shuttlecock detection and 3D trajectory estimation"""

import cv2
import numpy as np
from ultralytics import YOLO

# Shuttlecock class ID (custom model or adapted from COCO)
# If using TrackNetV3, this would be a separate detector


def detect_shuttlecock(frame, model, conf=0.25):
    """
    Detect shuttlecock in frame using TrackNetV3 or YOLO11-High-FPS.
    
    Args:
        frame: Input image frame
        model: TrackNetV3 or YOLO11 model optimized for high-FPS
        conf: Confidence threshold
    
    Returns:
        List of dicts with bbox, track_id, and confidence
    """
    results = model(frame, conf=conf, verbose=False)
    
    detections = []
    for result in results:
        boxes = result.boxes
        for i, box in enumerate(boxes):
            class_id = int(box.cls[0])
            # Class 0 could be shuttlecock depending on model training
            if class_id == 0:  # shuttlecock class
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                
                detections.append({
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "class_id": class_id,
                })
    
    return detections


def estimate_3d_trajectory(detections, court_homography, frame_rate=60):
    """
    Estimate 3D trajectory of shuttlecock using homography and frame timing.
    
    Args:
        detections: List of shuttlecock detections with bbox and timestamp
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
        z_estimate = None  # Would need multi-camera or structured lighting
        
        # Calculate speed if we have previous position
        speed_kmh = None
        if i > 0 and trajectory:
            prev = trajectory[-1]
            dt = 1.0 / frame_rate  # time between frames
            if prev["court_x"] is not None and court_x is not None:
                dist_m = np.sqrt((court_x - prev["court_x"])**2 + (court_y - prev["court_y"])**2)
                speed_mps = dist_m / dt
                speed_kmh = speed_mps * 3.6
        
        trajectory.append({
            "frame": i,
            "court_x": court_x,
            "court_y": court_y,
            "z_estimate": z_estimate,
            "speed_kmh": speed_kmh,
            "confidence": det["confidence"],
        })
    
    return trajectory


def pixel_to_court_coords(H, pixel_x, pixel_y):
    """Convert pixel coordinates to court coordinates using homography."""
    pt = np.array([[[pixel_x, pixel_y]]], dtype=np.float32)
    court_pt = cv2.perspectiveTransform(pt, H)[0][0]
    return float(court_pt[0]), float(court_pt[1])