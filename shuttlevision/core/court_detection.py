"""Court keypoint detection and homography matrix computation"""

import cv2
import numpy as np

# BWF Standard Court Dimensions (meters)
# Singles: 13.4m × 5.18m
# Doubles: 13.4m × 6.1m

COURT_DIMENSIONS = {
    "singles": (13.4, 5.18),
    "doubles": (13.4, 6.1),
}


def compute_homography(court_keypoints, court_type="doubles"):
    """
    Compute homography matrix from camera coordinates to court coordinates.
    
    Args:
        court_keypoints: List of 4 (x, y) pixel coordinates for court corners
                        [top-left, top-right, bottom-right, bottom-left]
        court_type: "singles" or "doubles"
    
    Returns:
        H: 3x3 homography matrix
    """
    h, w = COURT_DIMENSIONS[court_type]
    
    # Define target points in court coordinates (meters)
    target_pts = np.array([
        [0, 0],                          # top-left
        [w, 0],                          # top-right
        [w, h],                          # bottom-right
        [0, h],                          # bottom-left
    ], dtype=np.float32)
    
    # Convert source keypoints to numpy array
    src_pts = np.array(court_keypoints, dtype=np.float32).reshape(-1, 1, 2)
    
    # Compute homography
    H, mask = cv2.findHomography(src_pts, target_pts, method=cv2.RANSAC)
    
    return H, mask


def pixel_to_court_coords(H, pixel_x, pixel_y):
    """
    Convert pixel coordinates to court coordinates (meters).
    
    Args:
        H: 3x3 homography matrix
        pixel_x: x pixel coordinate
        pixel_y: y pixel coordinate
    
    Returns:
        (x, y): court coordinates in meters
    """
    pt = np.array([[[pixel_x, pixel_y]]], dtype=np.float32)
    court_pt = cv2.perspectiveTransform(pt, H)[0][0]
    return float(court_pt[0]), float(court_pt[1])