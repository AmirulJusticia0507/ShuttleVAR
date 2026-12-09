#!/usr/bin/env python3
"""ShuttleVision: Single-Camera Badminton VAR & Match Analytics"""

import argparse
import sys

def main():
    parser = argparse.ArgumentParser(description="ShuttleVision Badminton VAR System")
    parser.add_argument("--source", required=True, help="Path to input video")
    parser.add_argument("--court-type", required=True, choices=["singles", "doubles"], help="Court type")
    parser.add_argument("--fps", type=int, default=60, help="Video FPS")
    parser.add_argument("--export-json", help="Path to export match stats JSON")
    parser.add_argument("--save-var-clips", action="store_true", help="Save VAR line-call clips")
    args = parser.parse_args()
    
    print(f"ShuttleVision starting...")
    print(f"  Source: {args.source}")
    print(f"  Court type: {args.court_type}")
    print(f"  FPS: {args.fps}")
    if args.export_json:
        print(f"  Export JSON: {args.export_json}")
    if args.save_var_clips:
        print(f"  Save VAR clips: enabled")
    
    print("\n[Phase 1] Setting up environment and loading models...")
    print("[Phase 2] Starting court keypoint detection...")
    print("[Phase 3] Starting player segmentation and tracking...")
    print("[Phase 4] Starting shuttlecock detection and 3D trajectory...")
    print("[Phase 5] Running logic and event engine...")
    print("[Phase 6] Generating match statistics and exporting...")

if __name__ == "__main__":
    main()