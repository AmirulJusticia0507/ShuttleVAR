# ShuttleVision Project Todo List

## Project Overview
Computer vision AI system for badminton matches using single camera static setup. Features: automated line-call, player tracking, 3D shuttlecock trajectory, pose-based shot classification, and rally statistics.

## Phase 1: Setup & Environment
- [x] Analyze documentation and requirements
- [ ] Setup Python 3.10+ environment with PyTorch + CUDA
- [ ] Install dependencies from requirements.txt
- [ ] Configure camera calibration and homography setup

## Phase 2: Core Pipeline Development
- [ ] **1. Court Keypoint Detection**
  - Detect court boundary keypoints
  - Compute homography matrix for 2D top-down view transformation
  - Transform pixel coordinates to BWF standard court dimensions (13.4m × 6.1m)

- [ ] **2. Player Segmentation + Pose + ByteTrack**
  - YOLO11-Seg for body and racket segmentation
  - YOLO11-Pose / RTMPose for keypoint extraction (shoulders, elbows, wrists, knees)
  - ByteTrack for multi-object tracking (max 4 players in doubles)
  - Track player IDs consistently even during interactions

- [ ] **3. Shuttlecock Detection & 3D Trajectory**
  - TrackNetV3 or YOLO11 (High-FPS) for shuttlecock tracking
  - Handle small size and high speed (motion blur challenge)
  - 3D reconstruction for smash contact height, angle, and speed estimation

## Phase 3: Logic & Event Engine
- [ ] **Line Call Engine**
  - IN/OUT determination based on homography-projected lines
  - Support for singles and doubles court dimensions
  - Landing coordinate calculation in meters

- [ ] **Shot Classifier**
  - Service, Clear/Lob, Drop Shot, Smash, Drive, Netting
  - Combine pose estimation with shuttlecock trajectory direction

- [ ] **Rally Segmentation & Stats Export**
  - Auto-cut video based on rally duration
  - Rekap: skor, persentase kemenangan rallies, rasio unforced errors
  - Distribusi area jatuh bola (landing area distribution)
  - Export JSON / CSV / Dashboard format

## Phase 4: Testing & MVP
- [ ] Test with sample video (doubles/singles matches)
- [ ] Validate line-call accuracy
- [ ] Generate output stats and heatmap
- [ ] Documentation of usage and configuration

## Phase 5: Enhancement
- [ ] Simple UI for video input and result preview
- [ ] Performance optimization (FP16, batch processing)
- [ ] Support various camera resolutions and FPS (60/120 FPS)

## Priority MVP
**Focus on Line-Call & Rally Cutter** - These features provide the most immediate value for players. No more debating out/in calls and easy highlight generation.

**Local Dataset:** Start collecting local match recordings from GOR with court-side or pole-backed camera angles.

## Technical Notes
- Camera: Minimum 60-120 FPS, minimum 1080p resolution
- Recommended: Elevated angle from behind the court (not obstructed by players)
- Shuttlecock speed: Much faster than padel ball - need heatmap-based tracker (TrackNet)
- No floor bounce: Shuttlecock contact with floor ends the rally immediately
- Court calibration: Homography matrix to map pixel coordinates to standard BWF court

## Output Format Example (match_stats.json)
```json
{
  "match_id": "GOR_YOGYA_001",
  "court_type": "doubles",
  "total_rallies": 42,
  "rallies": [
    {
      "rally_id": 1,
      "duration_sec": 14.2,
      "total_shots": 11,
      "winner_side": "near",
      "end_reason": "LINE_CALL_IN",
      "landing_coordinate_m": [5.98, 13.32],
      "max_smash_speed_kmh": 284.5
    }
  ]
}