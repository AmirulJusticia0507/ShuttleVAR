#!/usr/bin/env python3
"""Test script for ShuttleVision pipeline demonstration.

This script demonstrates the full pipeline using synthetic data.
In production, replace with actual video processing.
"""

import sys
import os
import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.court_detection import compute_homography, pixel_to_court_coords
from core.player_tracking import detect_players, byte_track_update
from core.shuttlecock_tracking import detect_shuttlecock, estimate_3d_trajectory
from core.line_call_engine import LineCallEngine
from core.shot_classifier import ShotClassifier
from core.rally_segmentation import detect_rally_boundaries, export_match_stats_json


def create_synthetic_court_keypoints(court_type="doubles"):
    """Create synthetic court keypoints for homography computation."""
    h, w = {
        "singles": (13.4, 5.18),
        "doubles": (13.4, 6.1),
    }[court_type]
    
    # Simulate 4 corner keypoints detected from camera feed
    # In real implementation, these would be detected via computer vision
    keypoints = [
        [100, 100],    # top-left (detected pixel coordinate)
        [1100, 100],   # top-right
        [1100, 700],   # bottom-right
        [100, 700],    # bottom-left
    ]
    
    # Compute homography
    H, mask = compute_homography(keypoints, court_type)
    return H, keypoints


def test_line_call():
    """Test line call functionality."""
    print("\n=== Testing Line Call Engine ===")
    
    H, keypoints = create_synthetic_court_keypoints("doubles")
    engine = LineCallEngine(H, "doubles")
    
    # Test various landing points
    test_cases = [
        ("Center court", (6.7, 3.0), "IN"),      # Center of doubles court
        ("Near baseline", (6.7, 0.5), "IN"),     # Close to baseline
        ("Near sideline", (0.5, 3.0), "IN"),    # Close to sideline
        ("Outside court", (20, 3.0), "OUT"),     # Outside x bounds
        ("Outside court y", (6.7, -1), "OUT"),   # Outside y bounds
    ]
    
    for desc, coord, expected in test_cases:
        result = engine.is_out(coord)
        status = "PASS" if result == expected else "FAIL"
        print(f"  {status}: {desc} at {coord} -> {result} (expected {expected})")
    
    # Test landing area classification
    for desc, coord, _ in test_cases:
        area = engine.classify_landing_area(coord)
        print(f"  Landing area for {desc}: {area}")


def test_shot_classification():
    """Test shot classification."""
    print("\n=== Testing Shot Classifier ===")
    
    classifier = ShotClassifier()
    
    # Test various shot types with synthetic pose/trajectory data
    test_cases = [
        ("Smash", 280, -45, "smash"),
        ("Clear", 120, 60, "clear_lob"),
        ("Drop Shot", 80, -55, "drop_shot"),
        ("Drive", 150, 10, "drive"),
        ("Netting", 30, 0, "netting"),
    ]
    
    for name, speed, angle, expected in test_cases:
        # Create synthetic keypoints (None for quick test)
        pose_kpts = None
        trajectory = {"speed_kmh": speed, "angle": angle}
        
        shot_type, confidence = classifier.classify(pose_kpts, trajectory, (6.7, 3.0))
        status = "PASS" if shot_type == expected else "FAIL"
        print(f"  {status}: {name} -> {shot_type} (expected {expected}, conf={confidence:.2f})")


def test_rally_segmentation():
    """Test rally segmentation."""
    print("\n=== Testing Rally Segmentation ===")
    
    # Synthetic shuttlecock detection timeline
    # Format: {frame, timestamp, confidence}
    synthetic_detections = []
    
    # Simulate a 20-second match at 60 FPS
    fps = 60
    duration = 20  # seconds
    total_frames = fps * duration
    
    # Create some rally periods with gaps
    # Rally 1: frames 0-300 (5 seconds)
    for f in range(0, 300):
        synthetic_detections.append({
            "frame": f,
            "timestamp": f / fps,
            "confidence": 0.8,
        })
    
    # Gap of 3 seconds (no shuttlecock)
    # Rally 2: frames 500-800 (5 seconds)
    for f in range(500, 800):
        synthetic_detections.append({
            "frame": f,
            "timestamp": f / fps,
            "confidence": 0.85,
        })
    
    # Very short rally 3: frames 900-950 (1.5 seconds)
    for f in range(900, 950):
        synthetic_detections.append({
            "frame": f,
            "timestamp": f / fps,
            "confidence": 0.75,
        })
    
    rallies = detect_rally_boundaries(synthetic_detections, min_rally_duration=0.5, max_gap=2.0)
    
    print(f"  Detected {len(rallies)} rallies from synthetic data")
    for r in rallies:
        print(f"    Rally {r['rally_id']}: {r['duration_sec']}s, {r['total_shots']} shots, "
              f"{r['end_reason']}, winner={r['winner_side']}")
    
    # Export JSON
    stats = export_match_stats_json(rallies, match_id="TEST_001", court_type="doubles")
    print(f"  Stats exported: {stats['match_id']}, {stats['summary']['total_rallies']} rallies")


def main():
    print("=" * 60)
    print("ShuttleVision Pipeline Test (Synthetic Data)")
    print("=" * 60)
    
    test_line_call()
    test_shot_classification()
    test_rally_segmentation()
    
    print("\n" + "=" * 60)
    print("Test complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()