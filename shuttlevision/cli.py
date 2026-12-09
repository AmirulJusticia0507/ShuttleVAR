#!/usr/bin/env python3
"""CLI interface for ShuttleVision Badminton VAR System."""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.court_detection import compute_homography, pixel_to_court_coords
from core.player_tracking import detect_players, byte_track_update
from core.shuttlecock_tracking import detect_shuttlecock, estimate_3d_trajectory
from core.line_call_engine import LineCallEngine
from core.shot_classifier import ShotClassifier
from core.rally_segmentation import detect_rally_boundaries, export_match_stats_json


def cmd_court_calibration(args):
    """Command: calibrate court from keypoints."""
    print("=== Court Calibration ===")
    
    # Get court keypoints (in real usage, these would be detected from video)
    court_type = args.court_type
    h, w = {"singles": (13.4, 5.18), "doubles": (13.4, 6.1)}[court_type]
    
    # Simulated detected keypoints from camera feed
    # Format: [[x1, y1], [x2, y2], [x3, y3], [x4, y4]] for 4 corners
    # These would come from actual court corner detection
    keypoints = [
        [args.keypoint_1_x, args.keypoint_1_y],  # top-left
        [args.keypoint_2_x, args.keypoint_2_y],  # top-right
        [args.keypoint_3_x, args.keypoint_3_y],  # bottom-right
        [args.keypoint_4_x, args.keypoint_4_y],  # bottom-left
    ]
    
    H, mask = compute_homography(keypoints, court_type)
    
    print(f"Court type: {court_type}")
    print(f"Homography matrix computed: {H.shape}")
    print(f"RANSAC inliers: {mask.sum()}/{mask.shape[0]}")
    
    # Demo: convert some pixel coordinates to court coordinates
    test_pixels = [
        (args.test_pixel_1_x, args.test_pixel_1_y),
        (args.test_pixel_2_x, args.test_pixel_2_y),
    ]
    
    print("\nPixel to court coordinate conversions:")
    for px, py in test_pixels:
        cx, cy = pixel_to_court_coords(H, px, py)
        print(f"  Pixel ({px}, {py}) -> Court ({cx:.2f}m, {cy:.2f}m)")


def cmd_analyze_video(args):
    """Command: analyze video file."""
    print(f"=== Video Analysis ===")
    print(f"  Source: {args.source}")
    print(f"  Court type: {args.court_type}")
    print(f"  FPS: {args.fps}")
    
    # In a real implementation, this would process the actual video
    # For now, demonstrate the pipeline flow with synthetic data
    
    H, keypoints = create_synthetic_court_keypoints(args.court_type)
    engine = LineCallEngine(H, args.court_type)
    classifier = ShotClassifier()
    
    # Synthetic shuttlecock detections
    fps = args.fps
    duration = args.duration
    total_frames = int(fps * duration)
    
    print(f"\nProcessing {total_frames} frames at {fps} FPS ({duration}s)")
    
    # Simulate shuttlecock detection timeline
    detections = []
    for frame in range(0, total_frames, 5):  # Every 5 frames
        # Simulate shuttlecock at varying positions
        progress = frame / total_frames
        # Shuttlecock moves from back to front
        x = 6.7 + progress * 2  # move from center toward front
        y = 3.0 - progress * 1.5  # move from center to net
        
        conf = 0.7 + (frame % 20) * 0.01  # varying confidence
        detections.append({
            "frame": frame,
            "timestamp": frame / fps,
            "confidence": round(conf, 2),
        })
    
    # Rally segmentation
    rallies = detect_rally_boundaries(detections, min_rally_duration=0.5, max_gap=2.0)
    
    print(f"\nDetected {len(rallies)} rallies")
    
    for r in rallies[:3]:  # Show first 3 rallies
        print(f"  Rally {r['rally_id']}: {r['duration_sec']}s, "
              f"{r['total_shots']} shots, {r['end_reason']}, "
              f"winner={r['winner_side']}")
    
    if len(rallies) > 3:
        print(f"  ... and {len(rallies) - 3} more rallies")
    
    # Export stats
    if args.export_json:
        stats = export_match_stats_json(
            rallies, match_id=args.match_id, court_type=args.court_type,
            output_path=args.export_json
        )
        print(f"\nStats exported to: {args.export_json}")
    
    # Shot classification demo
    print("\nShot classification (sample):")
    for r in rallies[:1]:
        # Simulate shot classification for first rally
        shot_type, confidence = classifier.classify(
            pose_keypoints=None,
            shuttlecock_trajectory={"speed_kmh": 200, "angle": -45},
            player_position=(6.7, 3.0)
        )
        print(f"  {shot_type} (confidence: {confidence:.2f})")


def create_synthetic_court_keypoints(court_type="doubles"):
    """Create synthetic court keypoints for homography computation."""
    h, w = {"singles": (13.4, 5.18), "doubles": (13.4, 6.1)}[court_type]
    
    # Simulate 4 corner keypoints detected from camera feed
    keypoints = [
        [100, 100],    # top-left (detected pixel coordinate)
        [1100, 100],   # top-right
        [1100, 700],   # bottom-right
        [100, 700],    # bottom-left
    ]
    
    from core.court_detection import compute_homography
    H, mask = compute_homography(keypoints, court_type)
    return H


def main():
    parser = argparse.ArgumentParser(description="ShuttleVision - Badminton VAR System")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Court calibration command
    calib_parser = subparsers.add_parser("calibrate", help="Calibrate court from keypoints")
    calib_parser.add_argument("--court-type", required=True, choices=["singles", "doubles"])
    calib_parser.add_argument("--keypoint-1-x", type=int, required=True, help="Top-left X pixel")
    calib_parser.add_argument("--keypoint-1-y", type=int, required=True, help="Top-left Y pixel")
    calib_parser.add_argument("--keypoint-2-x", type=int, required=True, help="Top-right X pixel")
    calib_parser.add_argument("--keypoint-2-y", type=int, required=True, help="Top-right Y pixel")
    calib_parser.add_argument("--keypoint-3-x", type=int, required=True, help="Bottom-right X pixel")
    calib_parser.add_argument("--keypoint-3-y", type=int, required=True, help="Bottom-right Y pixel")
    calib_parser.add_argument("--keypoint-4-x", type=int, required=True, help="Bottom-left X pixel")
    calib_parser.add_argument("--keypoint-4-y", type=int, required=True, help="Bottom-left Y pixel")
    calib_parser.add_argument("--test-pixel-1-x", type=int, required=True, help="Test pixel 1 X")
    calib_parser.add_argument("--test-pixel-1-y", type=int, required=True, help="Test pixel 1 Y")
    calib_parser.add_argument("--test-pixel-2-x", type=int, required=True, help="Test pixel 2 X")
    calib_parser.add_argument("--test-pixel-2-y", type=int, required=True, help="Test pixel 2 Y")
    
    # Analyze video command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze video match")
    analyze_parser.add_argument("--source", required=True, help="Path to input video file")
    analyze_parser.add_argument("--court-type", required=True, choices=["singles", "doubles"])
    analyze_parser.add_argument("--fps", type=int, default=60, help="Video FPS")
    analyze_parser.add_argument("--duration", type=int, default=30, help="Analysis duration in seconds")
    analyze_parser.add_argument("--export-json", help="Path to export match stats JSON")
    analyze_parser.add_argument("--match-id", default="MATCH_001", help="Match identifier")
    
    args = parser.parse_args()
    
    if args.command == "calibrate":
        cmd_court_calibration(args)
    elif args.command == "analyze":
        cmd_analyze_video(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()