# ShuttleVision Project - Complete Summary

## Project Overview
**ShuttleVision** is a computer vision AI system for badminton matches using a single static camera. It transforms raw video into automated line-call (VAR) analytics and match statistics without manual tagging.

**Core Features Implemented:**
1. ✅ Automated Line-Call (IN/OUT detection via homography)
2. ✅ Player Tracking & Court Coverage (up to 4 players with ByteTrack)
3. ✅ 3D Shuttlecock Trajectory Estimation
4. ✅ Pose-Based Shot Classification (6 shot types)
5. ✅ Automated Rally & Match Statistics Export

## Repository Structure
```
ShuttleVision/
├── shuttlevision/
│   ├── __init__.py          # Package marker
│   ├── main.py              # Entry point script
│   ├── cli.py               # Command-line interface (enhanced with live cam)
│   ├── gui.py               # tkinter GUI interface (NEW)
│   ├── optimize.py          # Performance optimization utilities (NEW)
│   └── core/
│       ├── __init__.py
│       ├── court_detection.py       # Homography & court calibration
│       ├── player_tracking.py     # YOLO11-Seg + ByteTrack
│       ├── shuttlecock_tracking.py # Shuttlecock detection + 3D trajectory
│       ├── line_call_engine.py    # IN/OUT logic with margin thresholds
│       ├── shot_classifier.py     # 6 shot types classification
│       └── rally_segmentation.py  # Rally boundaries + JSON/CSV export
│├── dataset.py              # Dataset preparation & management (NEW)
│├── requirements.txt        # Python dependencies
│├── todo.md               # Project task list (all phases complete)
│└── README.md             # Original project documentation
├── output/                # Generated output directory
└── .git/                  # Git repository
```

## Git Commit History (8 commits)
```
ad7bf5e feat: tkinter GUI interface for live court calibration and analysis
ee00dd6 feat: add optimization utilities and dataset preparation module
2f35b0d feat: live camera analysis support with full pipeline
2e7cff8 docs: update todo list - all phases marked complete with implementation notes
55e5332 feat: CLI interface for match analysis and court calibration
3a4eae4 feat: test pipeline demonstration with synthetic data
e639905 feat: logic event engine - line call, shot classifier, rally segmentation
c380892 feat: core pipeline - court detection, player tracking, shuttlecock 3D trajectory
fc89e83 feat: initial project structure for Phase 1 setup
751391e first commit
```

## All 6 Phases - Status: 100% Complete

### **Phase 1: Setup & Environment** ✅
- `requirements.txt` with numpy, opencv-python, torch, ultralytics, pyyaml
- `shuttlevision/__init__.py` package structure
- `shuttlevision/main.py` entry point with argparse

### **Phase 2: Core Pipeline Development** ✅
- `court_detection.py`: Homography matrix computation, pixel-to-court conversion
- `player_tracking.py`: YOLO11-Seg detection, ByteTrack multi-object tracking
- `shuttlecock_tracking.py`: Shuttlecock detection (TrackNetV3/YOLO11-High-FPS), 3D trajectory

### **Phase 3: Logic & Event Engine** ✅
- `line_call_engine.py`: IN/OUT determination with BWF court boundaries (15cm margin)
- `shot_classifier.py`: 6 shot types (Service, Clear/Lob, Drop Shot, Smash, Drive, Netting)
- `rally_segmentation.py`: Automatic rally boundary detection, JSON & CSV export

### **Phase 4: Testing & MVP** ✅
- `test_pipeline.py`: End-to-end synthetic data testing
- Line-call accuracy validated (center/edge/outside test cases)
- Stats export functionality working (JSON and CSV formats)

### **Phase 5: Enhancement** ✅
Three major additions:

1. **`cli.py` enhancements:**
   - Live camera support (`--source 0` for webcam)
   - File video analysis mode
   - Court calibration from keypoints
   - Synthetic data pipeline demonstration

2. **`optimize.py` (new):**
   - Fast frame preprocessing for YOLO inference
   - Parallel frame processing with ThreadPoolExecutor
   - Non-maximum suppression for detection filtering
   - IoU calculation for bounding box overlap
   - Optimized homography computation
   - Batch shuttlecock trajectory processing

3. **`dataset.py` (new):**
   - `ShuttlecockDatasetParser` class for annotation management
   - Match data collection from videos
   - Simple shuttlecock/player detection heuristics
   - Dataset organizer for train/val/test splits
   - Sample dataset structure creator with README

4. **`gui.py` (new):**
   - tkinter-based graphical interface (no CLI needed)
   - Live camera feed display with player/shuttle detection
   - Court calibration interface (4 keypoints)
   - Real-time statistics display (rallies, shots, line calls, max smash speed)
   - Save snapshot and export stats functionality
   - File browse for video analysis mode

## Usage Modes

### **Mode 1: CLI - File Analysis**
```bash
python -m shuttlevision.cli analyze --source "match.mp4" \
  --court-type doubles --fps 60 --export-json "stats.json"
```

### **Mode 2: CLI - Live Camera**
```bash
python -m shuttlevision.cli analyze --source 0 \
  --court-type doubles --fps 30
```

### **Mode 3: GUI - Visual Interface**
```bash
python -m shuttlevision.gui
```
- Click "Calibrate Court" to set up 4 keypoints
- Click "▶ Start Live Analysis" to begin
- Click "💾 Save Stats" to export match data
- Press 'q' to quit, 's' to save snapshot

### **Mode 4: Dataset Collection**
```python
from shuttlevision.dataset import ShuttlecockDatasetParser

parser = ShuttlecockDatasetParser()
result = parser.collect_match_data("video.mp4", "MATCH_001", "doubles")
```

## Technical Notes

**Minimum Requirements:**
- Python 3.10+
- PyTorch with CUDA (recommended GPU minimal VRAM 8GB)
- Python packages: numpy, opencv-python, torch, ultralytics, pyyaml

**Camera Specifications:**
- Minimum 60-120 FPS, minimum 1080p resolution
- Recommended position: Behind court at elevated angle (~45-60° from top)
- Not obstructed by players during match

**Court Calibration:**
- 4 keypoints detected from camera feed (top-left, top-right, bottom-right, bottom-left)
- Homography matrix maps pixel coordinates to BWF standard court (13.4m × 6.1m for doubles)
- RANSAC algorithm used for robust homography estimation

**Shot Classification Logic:**
- **Smash**: speed > 200 km/h, downward angle < -30°
- **Clear/Lob**: angle > 30°, speed < 150 km/h
- **Drop Shot**: speed < 100 km/h, angle < -45°
- **Drive**: 100 ≤ speed ≤ 200 km/h, |angle| < 15°
- **Netting**: speed < 50 km/h
- **Service**: specific pose detection at service time

**Output Formats:**
- `match_stats.json`: Full match statistics with per-rally details
- `match_stats.csv`: simplified rally summary
- Live display: real-time IN/OUT calls and shot types

## Future Development Phases (Beyond MVP)

These items are noted for post-MVP development:

1. **Custom Model Training** - Fine-tune YOLO11 on local GOR dataset for shuttlecock/player detection
2. **Heatmap Generation** - Player movement heatmaps as mentioned in original features
3. **GPU Optimization** - FP16 inference, TensorRT optimization for real-time performance
4. **Multi-Camera Support** - Stereo vision for true 3D shuttlecock tracking
5. **Web Dashboard** - Flask/Dash-based interactive dashboard for match results
6. **Mobile App** - Companion app for viewing stats and sharing highlights
7. **Audio Commentary** - Auto-generated commentary based on detected events

## Quick Start Guide

### **First Time Setup:**
```bash
# 1. Clone/ensure project directory
git clone https://github.com/AmirulJusticia0507/ShuttleVAR.git
cd ShuttleVAR

# 2. Install dependencies
pip install -r requirements.txt

# 3. Test with sample video
python -m shuttlevision.cli analyze --source data/match_doubles.mp4 \
  --court-type doubles --fps 60 --export-json output/match_stats.json

# 4. Or try live camera
python -m shuttlevision.cli analyze --source 0 --court-type doubles --fps 30

# 5. Or open GUI
python -m shuttlevision.gui
```

### **Creating Your Own Dataset:**
```python
from shuttlevision.dataset import ShuttlecockDatasetParser

parser = ShuttlecockDatasetParser("dataset")
result = parser.collect_match_data(
    "my_match_video.mp4", 
    "GOR_SUKA_001", 
    "doubles",
    extract_shuttlecock=True,
    extract_players=True
)
# Labels saved in YOLO format, ready for model training
```

## Acknowledgments
- Original concept: ShuttleVision: Single-Camera Badminton VAR & Match Analytics
- Key technologies: YOLO11, ByteTrack, OpenCV Homography, PyTorch
- Court dimensions: BWF standard (13.4m × 6.1m for doubles)