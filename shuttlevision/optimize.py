"""Performance optimization utilities for ShuttleVision."""

import numpy as np
import cv2
from concurrent.futures import ThreadPoolExecutor


def preprocess_frame_fast(frame, target_size=None, normalize=False):
    """
    Fast frame preprocessing for improved YOLO inference speed.
    
    Args:
        frame: Input BGR frame
        target_size: Resize to (width, height) None for no resize
        normalize: Whether to normalize pixel values to [0, 1]
    
    Returns:
        preprocessed: Preprocessed frame ready for model inference
    """
    # Resize if target specified
    if target_size:
        frame = cv2.resize(frame, target_size)
    
    # Convert to RGB if needed (YOLO expects RGB)
    if len(frame.shape) == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1] if requested
    if normalize:
        frame = frame.astype(np.float32) / 255.0
    
    # Add batch dimension if needed for model input
    # return frame[np.newaxis, ...]
    
    return frame


def parallel_frame_processing(frames, process_func, num_workers=2):
    """
    Process multiple frames in parallel using thread pool.
    
    Args:
        frames: List of frame arrays
        process_func: Function to apply to each frame
        num_workers: Number of parallel workers
    
    Returns:
        results: List of processed results
    """
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(process_func, frames))
    return results


def reduce_detection_overhead(detections, score_threshold=0.5, nms_iou=0.45):
    """
    Reduce detection overhead by applying simple non-maximum suppression
    and threshold filtering.
    
    Args:
        detections: List of dicts with 'bbox', 'confidence', 'class_id'
        score_threshold: Minimum confidence to keep detection
        nms_iou: IoU threshold for NMS
    
    Returns:
        filtered: Reduced list of detections
    """
    # Filter by confidence score
    filtered = [d for d in detections if d.get("confidence", 0) >= score_threshold]
    
    if not filtered:
        return []
    
    # Simple NMS based on bounding box overlap
    filtered.sort(key=lambda x: x.get("confidence", 0), reverse=True)
    keep = []
    
    while filtered:
        current = filtered.pop(0)
        keep.append(current)
        
        # Remove overlapping detections
        remaining = []
        for det in filtered:
            iou = calculate_iou(current["bbox"], det["bbox"])
            if iou < nms_iou:
                remaining.append(det)
        filtered = remaining
    
    return keep


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        iou: IoU value in [0, 1]
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    # Intersection area
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    # Union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = box1_area + box2_area - intersection
    
    return intersection / union if union > 0 else 0


def optimize_homography_calculation(keypoints_list, court_type="doubles", 
                                   use_ransac=True, ransac_reproj_thresh=5.0):
    """
    Optimized homography computation with optional RANSAC.
    
    Args:
        keypoints_list: List of keypoint arrays
        court_type: "singles" or "doubles"
        use_ransac: Whether to use RANSAC for robustness
        ransac_reproj_thresh: RANSAC reprojection threshold in pixels
    
    Returns:
        H: Homography matrix or None if computation fails
    import numpy as np
    import cv2
    
    h, w = {"singles": (13.4, 5.18), "doubles": (13.4, 6.1)}[court_type]
    
    target_pts = np.array([
        [0, 0], [w, 0], [w, h], [0, h]
    ], dtype=np.float32)
    
    keypoints = np.array(keypoints_list, dtype=np.float32).reshape(-1, 2)
    
    if use_ransac:
        H, mask = cv2.findHomography(keypoints, target_pts, method=cv2.RANSAC,
                                     ransacReprojThreshold=ransac_reproj_thresh)
    else:
        H, mask = cv2.findHomography(keypoints, target_pts, method=cv2.LMEDS)
    
    return H


def batch_process_shuttlecock_detections(detections_list, court_homography, 
                                         fps=60, min_speed=0, max_speed=500):
    """
    Batch process shuttlecock detections for 3D trajectory estimation.
    
    Args:
        detections_list: List of detection dicts with bbox, timestamp, confidence
        court_homography: 3x3 homography matrix
        fps: Video FPS
        min_speed: Minimum speed filter (km/h)
        max_speed: Maximum speed filter (km/h)
    
    Returns:
        trajectory: List of trajectory points with court coordinates and speed
    """
    import numpy as np
    
    trajectory = []
    prev_court_pos = None
    prev_time = None
    
    for i, det in enumerate(detections_list):
        # Get center point
        x1, y1, x2, y2 = det["bbox"]
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        
        # Convert to court coordinates
        court_x, court_y = pixel_to_court_coords(court_homography, center_x, center_y)
        
        # Calculate speed
        speed_kmh = None
        if prev_court_pos is not None and prev_time is not None:
            dt = det["timestamp"] - prev_time
            if dt > 0:
                dist = np.sqrt((court_x - prev_court_pos[0])**2 + (court_y - prev_court_pos[1])**2)
                # speed_mps = dist / dt
                # speed_kmh = speed_mps * 3.6
                speed_kmh = min(max(dist * fps * 0.01, min_speed), max_speed)  # Approximate
        
        trajectory.append({
            "frame": det.get("frame", i),
            "timestamp": det.get("timestamp", i / fps),
            "court_x": court_x,
            "court_y": court_y,
            "speed_kmh": speed_kmh,
            "confidence": det.get("confidence", 0.0),
        })
        
        prev_court_pos = (court_x, court_y)
        prev_time = det.get("timestamp", i / fps)
    
    return trajectory