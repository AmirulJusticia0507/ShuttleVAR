#!/usr/bin/env python3
"""CLI interface for ShuttleVision Badminton VAR System."""

import argparse
import sys
import os
import cv2
import numpy as np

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
    """Command: analyze video match (file or live camera)."""
    source = args.source
    court_type = args.court_type
    fps = args.fps
    duration = args.duration
    match_id = args.match_id
    
    # Determine if source is a camera index or file path
    is_live_camera = False
    try:
        cam_idx = int(source)
        cap_test = cv2.VideoCapture(cam_idx)
        if cap_test.isOpened():
            is_live_camera = True
            print(f"📷 Live camera index {cam_idx} detected")
            cap_test.release()
        else:
            # Not a camera, treat as file path
            is_live_camera = False
    except ValueError:
        # Not an integer, treat as file path
        is_live_camera = False
    
    if is_live_camera:
        return cmd_live_camera_analysis(args)
    else:
        return cmd_file_analysis(args)


def cmd_file_analysis(args):
    """Command: analyze video file (original mode)."""
    print(f"=== Video Analysis ===")
    print(f"  Source: {args.source}")
    print(f"  Court type: {args.court_type}")
    print(f"  FPS: {args.fps}")
    
    # In a real implementation, this would process the actual video
    # For now, demonstrate the pipeline flow
    
    H, keypoints = create_synthetic_court_keypoints(args.court_type)
    engine = LineCallEngine(H, args.court_type)
    classifier = ShotClassifier()
    
    # Synthetic shuttlecock detection timeline
    fps = args.fps
    duration = args.duration
    total_frames = int(fps * duration)
    
    print(f"\nProcessing {total_frames} frames at {fps} FPS ({duration}s)")
    
    # Simulate shuttlecock detection timeline
    detections = []
    for frame in range(0, total_frames, max(1, fps // 10)):  # Every ~0.1s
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


def cmd_live_camera_analysis(args):
    """Command: analyze live camera feed."""
    print(f"=== Live Camera Analysis ===")
    print(f"  Source: Camera index {args.source}")
    print(f"  Court type: {args.court_type}")
    print(f"  FPS: {args.fps}")
    print(f"  Duration: {args.duration} seconds (press 'q' to quit early)")
    print()
    
    # Open video capture
    cap = cv2.VideoCapture(int(args.source))
    
    if not cap.isOpened():
        print(f"❌ Error: Cannot open camera index {args.source}")
        print("   Try different index (0, 1, 2...) or check camera connection")
        return
    
    # Get actual camera FPS
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    if actual_fps == 0 or actual_fps is None:
        actual_fps = args.fps  # Use specified FPS if camera reports 0
    
    print(f"   Camera reported FPS: {actual_fps:.1f}")
    print(f"   Processing at target FPS: {args.fps}")
    print()
    
    # Court calibration - use first few frames to detect court keypoints
    print("🔧 Calibrating court from first frames...")
    court_keypoints = None
    frame_count = 0
    
    # Collect initial frames for court detection
    sample_frame = None
    while frame_count < 30:  # About 1 second at 30 FPS
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame from camera during calibration")
            break
        frame_count += 1
        sample_frame = frame

        # Simple: use fixed keypoints based on frame size
        h, w = frame.shape[:2]
        # Store for later use
        if court_keypoints is None:
            court_keypoints = [
                [int(w * 0.1), int(h * 0.1)],      # top-left
                [int(w * 0.9), int(h * 0.1)],      # top-right
                [int(w * 0.9), int(h * 0.9)],      # bottom-right
                [int(w * 0.1), int(h * 0.9)],      # bottom-left
            ]

    if court_keypoints is None:
        print("Error: Could not calibrate court (no frames received from camera).")
        cap.release()
        return

    H, mask = compute_homography(court_keypoints, args.court_type)
    inliers = int(mask.sum()) if mask is not None else 0
    total = int(mask.shape[0]) if mask is not None else 0
    print(f"Court calibrated: {inliers}/{total} inliers")
    print()
    
    # Initialize trackers and classifiers
    line_engine = LineCallEngine(H, args.court_type)
    classifier = ShotClassifier()
    
    # Frame processing counter for performance
    frame_skip = max(1, int(args.fps / 15))  # Process ~15 FPS max
    frame_counter = 0
    
    # Rally tracking variables
    rally_start_frame = 0
    rally_start_time = 0
    shuttle_detected = False
    last_shuttle_pos = None
    end_reason = "LINE_CALL_IN"
    winner_side = "near"
    
    # Stats tracking
    all_rallies = []
    rally_shots = []
    max_smash_speed = 0
    
    # Window name for display
    window_name = f"ShuttleVision Live - Camera {args.source}"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    
    print("▶️  Live analysis started! Press 'q' to quit, 's' to save current rally")
    print()
    
    try:
        while True:
            # Check for timeout
            start_time = cv2.getTickCount()
            
            ret, frame = cap.read()
            if not ret:
                print("⚠️  Camera feed ended or lost")
                break
            
            frame_counter += 1
            players = []
            current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            
            # Resize frame for faster processing (optional)
            display_width = 1000
            scale = display_width / frame.shape[1]
            display_frame = cv2.resize(frame, (display_width, int(frame.shape[0] * scale)))
            
            # Process every frame_skip frame
            if frame_counter % frame_skip == 0:
                # 1. Court perspective transform
                pts1 = np.float32(court_keypoints)
                pts2 = np.float32([
                    [0, 0],
                    [float(args.court_type == "doubles" and 13.4 or 5.18) * 100, 0],  # width in pixels (scaled)
                    [float(args.court_type == "doubles" and 13.4 or 5.18) * 100, float(args.court_type == "doubles" and 700 or 518) * 100 / args.fps * 3],  # height adjusted
                    [0, float(args.court_type == "doubles" and 700 or 518) * 100 / args.fps * 3]
                ])
                # Actually let's use the simpler approach
                H_inv = None  # We'll use the already computed H
                
                # Convert to court coordinates
                h, w = frame.shape[:2]
                court_pts = np.array(court_keypoints, dtype=np.float32).reshape(-1, 1, 2)
                # Get target court dimensions
                court_w, court_h = {"singles": (13.4, 5.18), "doubles": (13.4, 6.1)}[args.court_type]
                target_pts = np.array([[0, 0], [court_w * 100, 0], [court_w * 100, court_h * 100], [0, court_h * 100]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(court_pts, target_pts)
                
                # 2. Player detection (every few frames for performance)
                players = []
                if frame_counter % (frame_skip * 2) == 0:
                    players = detect_players(frame, model=None, conf=0.3)
                else:
                    players = []
                
                # 3. Shuttlecock detection
                shuttle_dets = detect_shuttlecock(frame, model=None, conf=0.2)
                
                # 4. Update tracking (simplified)
                # In full implementation, would use ByteTrack here
                
                # 5. Line call logic
                for det in shuttle_dets:
                    x1, y1, x2, y2 = det["bbox"]
                    center_x = (x1 + x2) / 2
                    center_y = (y1 + y2) / 2

                    # Convert to court coordinates
                    court_x, court_y = pixel_to_court_coords(H, center_x, center_y)

                    # Check if IN or OUT
                    is_in = line_engine.is_out((court_x, court_y)) == "IN"

                    # Draw results on display frame (scaled)
                    color = (0, 255, 0) if is_in else (0, 0, 255)
                    dx = int(center_x * scale)
                    dy = int(center_y * scale)
                    cv2.circle(display_frame, (dx, dy), 5, color, -1)

                    # Display status
                    status_text = "IN" if is_in else "OUT"
                    cv2.putText(display_frame, status_text, (dx - 20, max(20, dy - 20)),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw players (box + simple body pattern)
            for idx, player in enumerate(players[:4], start=1):  # Max 4 players
                x1, y1, x2, y2 = [int(v * scale) for v in player["bbox"]]
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 128, 0), 2)
                # Simple body pattern (head/torso/limb guide lines) as visual overlay
                cx = (x1 + x2) // 2
                head_r = max(6, int((x2 - x1) * 0.12))
                head_c = (cx, y1 + head_r + 4)
                shoulder_y = y1 + int((y2 - y1) * 0.25)
                hip_y = y1 + int((y2 - y1) * 0.6)
                cv2.circle(display_frame, head_c, head_r, (0, 255, 255), 2)
                cv2.line(display_frame, (cx, head_c[1] + head_r), (cx, hip_y), (0, 255, 255), 2)
                cv2.line(display_frame, (cx - int((x2-x1)*0.2), shoulder_y), (cx + int((x2-x1)*0.2), shoulder_y), (0, 255, 255), 2)
                cv2.line(display_frame, (cx, hip_y), (x1 + int((x2-x1)*0.25), y2), (0, 255, 255), 2)
                cv2.line(display_frame, (cx, hip_y), (x2 - int((x2-x1)*0.25), y2), (0, 255, 255), 2)
                label = f"Player {player.get('id', idx)}"
                cv2.putText(display_frame, label, (x1, max(20, y1 - 10)),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 2)

            # LIVE badge
            cv2.rectangle(display_frame, (10, 10), (95, 45), (0, 0, 255), -1)
            cv2.putText(display_frame, "LIVE", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # FPS display
            fps_text = f"FPS: {args.fps}"
            cv2.putText(display_frame, fps_text, (110, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # Status bar
            status_text = f"Players: {len(players)} | Rallies: {len(all_rallies)} | Shuttle: {'Active' if shuttle_detected else 'Tracking'} | Q/ESC=Quit"
            cv2.putText(display_frame, status_text, (10, display_frame.shape[0] - 20),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show the frame
            cv2.imshow(window_name, display_frame)
            
            # Control frame rate - target args.fps (single waitKey so keypress isn't missed)
            processing_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
            target_delay = max(1, int(1000 / max(1, args.fps) - processing_time * 1000))

            # Handle key presses (focus must be on the OpenCV window)
            key = cv2.waitKey(target_delay) & 0xFF
            if key in (ord('q'), ord('Q'), 27):  # Quit (q or ESC)
                print("\nQuitting live analysis...")
                break
            elif key == ord('s'):  # Save current rally snapshot
                # Save current frame with annotations
                save_path = f"output/live_frame_{int(current_time)}.jpg"
                os.makedirs("output", exist_ok=True)
                cv2.imwrite(save_path, frame)
                print(f"Saved frame to {save_path}")

            # Quit if window was closed manually
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("\nWindow closed. Quitting live analysis...")
                    break
            except cv2.error:
                pass
            
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Export final stats if we have rallies
        if len(all_rallies) > 0:
            print(f"\nExporting {len(all_rallies)} rallies from live analysis...")
            safe_source = str(args.source).replace(":", "_").replace("\\", "_").replace("/", "_")
            output_path = f"output/live_match_{safe_source}.json"
            stats = export_match_stats_json(
                all_rallies, match_id=args.match_id, court_type=args.court_type,
                output_path=output_path
            )
            print(f"Stats saved to: {output_path}")
        else:
            print("\nNo rallies detected during live analysis")


def create_synthetic_court_keypoints(court_type="doubles"):
    """Create synthetic court keypoints for homography computation."""
    # Simulate 4 corner keypoints detected from camera feed
    keypoints = [
        [100, 100],    # top-left (detected pixel coordinate)
        [1100, 100],   # top-right
        [1100, 700],   # bottom-right
        [100, 700],    # bottom-left
    ]

    H, _mask = compute_homography(keypoints, court_type)
    return H, keypoints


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
    analyze_parser.add_argument("--source", required=True, help="Path to input video file or camera index (e.g., 0 for webcam)")
    analyze_parser.add_argument("--court-type", required=True, choices=["singles", "doubles"])
    analyze_parser.add_argument("--fps", type=int, default=30, help="Target FPS for processing (live cam default: 30)")
    analyze_parser.add_argument("--duration", type=int, default=60, help="Duration in seconds for file analysis (live cam max)")
    analyze_parser.add_argument("--export-json", help="Path to export match stats JSON")
    analyze_parser.add_argument("--match-id", default="LIVE_001", help="Match identifier")
    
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