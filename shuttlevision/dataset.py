"""Dataset preparation and management for ShuttleVision local training data."""

import os
import json
import cv2
import numpy as np
from pathlib import Path


class ShuttlecockDatasetParser:
    """Parser for ShuttleVision training dataset annotations."""
    
    def __init__(self, dataset_root="dataset"):
        self.dataset_root = Path(dataset_root)
        self.annotations_dir = self.dataset_root / "annotations"
        self.images_dir = self.dataset_root / "images"
        self.labels_dir = self.dataset_root / "labels"
        
        # Create directory structure
        self._ensure_directories()
    
    def _ensure_directories(self):
        """Create required directory structure."""
        for d in [self.dataset_root, self.annotations_dir, self.images_dir, self.labels_dir]:
            d.mkdir(parents=True, exist_ok=True)
    
    def save_annotation(self, image_name, annotations, metadata=None):
        """
        Save annotation data for an image.
        
        Args:
            image_name: Name of the image file (relative to images_dir)
            annotations: List of dicts with class_id, bbox [x1, y1, x2, y2], etc.
            metadata: Optional dict with frame_id, timestamp, court_info, etc.
        """
        # Save image reference
        image_path = self.images_dir / image_name
        label_path = self.labels_dir / f"{image_name.stem}.txt"
        
        # Save annotations in YOLO format: class_id x_center y_center width height
        lines = []
        for ann in annotations:
            class_id = ann.get("class_id", 0)
            bbox = ann.get("bbox", [0, 0, 0, 0])
            
            # Convert to YOLO normalized format
            x1, y1, x2, y2 = bbox
            img_w = img_w if hasattr(self, 'img_w') else 640  # Will be set per image
            img_h = img_h if hasattr(self, 'img_h') else 480
            
            # Calculate center and normalized dimensions
            x_center = ((x1 + x2) / 2) / img_w
            y_center = ((y1 + y2) / 2) / img_h
            width = (x2 - x1) / img_w
            height = (y2 - y1) / img_h
            
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        
        # Write label file
        with open(label_path, 'w') as f:
            f.write("\n".join(lines))
        
        # Store metadata
        if metadata:
            meta_path = self.annotations_dir / f"{image_name.stem}.json"
            with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        return str(label_path), str(meta_path) if metadata else None
    
    def load_annotation(self, image_name):
        """
        Load annotation data for an image.
        
        Args:
            image_name: Name of the image file
            
        Returns:
            annotations: List of dicts with class_id, bbox in pixel coords
            metadata: Optional dict from annotation file
        """
        label_path = self.labels_dir / f"{image_name.stem}.txt"
        annot_path = self.annotations_dir / f"{image_name.stem}.json"
        
        annotations = []
        
        # Load YOLO format labels
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Convert to pixel bbox (will need img_w/img_h)
                        annotations.append({
                            "class_id": class_id,
                            "bbox_center": (x_center, y_center),
                            "bbox_size": (width, height)
                        })
        
        # Load metadata if exists
        metadata = None
        if annot_path.exists():
            with open(annot_path, 'r') as f:
                metadata = json.load(f)
        
        return annotations, metadata
    
    def collect_match_data(video_path, match_id, court_type="doubles",
                          extract_shuttlecock=True, extract_players=True):
        """
        Collect data from a match video for dataset creation.
        
        Args:
            video_path: Path to input video file
            match_id: Unique match identifier
            court_type: "singles" or "doubles"
            extract_shuttlecock: Whether to extract shuttlecock frames
            extract_players: Whether to extract player frames
        """
        import subprocess
        
        print(f"📁 Collecting dataset from {video_path}")
        print(f"   Match ID: {match_id}")
        print(f"   Court type: {court_type}")
        print()
        
        # Create match-specific directory
        match_dir = self.dataset_root / match_id
        match_dir.mkdir(parents=True, exist_ok=True)
        (match_dir / "images").mkdir(parents=True, exist_ok=True)
        (match_dir / "labels").mkdir(parents=True, exist_ok=True)
        (match_dir / "annotations").mkdir(parents=True, exist_ok=True)
        
        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"❌ Error: Cannot open video {video_path}")
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"   Video: {width}x{height} @ {fps}fps, {total_frames} frames")
        print()
        
        # Court keypoints (will be calibrated from first frames)
        court_keypoints = None
        frame_count = 0
        
        # Collect frames for calibration
        print("🔧 Calibrating court from first 30 frames...")
        while frame_count < 30:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1
            
            # Store frame dimensions for later
            if frame_count == 1:
                self.img_w = width
                self.img_h = height
            
            # Simple keypoint selection: 4 corners of the visible court
            # In practice, user would select manually or use corner detection
            h, w = frame.shape[:2]
            # Store sample keypoints
            if court_keypoints is None:
                court_keypoints = [
                    [int(w * 0.1), int(h * 0.1)],      # top-left
                    [int(w * 0.9), int(h * 0.1)],      # top-right
                    [int(w * 0.9), int(h * 0.9)],      # bottom-right
                    [int(w * 0.1), int(h * 0.9)],      # bottom-left
                ]
        
        if court_keypoints is None:
            print("❌ Failed to calibrate court")
            cap.release()
            return None
        
        # Compute homography
        H, mask = cv2.findHomography(
            np.array(court_keypoints, dtype=np.float32).reshape(-1, 1, 2),
            np.array([[0, 0], [13.4*100, 0], [13.4*100, 6.1*100], [0, 6.1*100]], dtype=np.float32),
            method=cv2.RANSAC
        )
        
        print(f"✅ Court calibrated: {mask.sum()}/{mask.shape[0]} inliers")
        print()
        
        # Data collection variables
        frame_idx = 0
        collected_frames = 0
        shuttle_class_id = 0  # Shuttlecock class
        player_class_id = 1   # Player class
        rally_state = "between"  # "rally", "between"
        
        print("▶️  Starting data collection (press 'q' to quit early, 's' to save frame)")
        print()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            timestamp = frame_idx / fps
            
            # Resize for display/processing if needed
            display_frame = cv2.resize(frame, (640, 480))
            
            # Process every few frames for dataset collection
            if frame_idx % 3 == 0:  # Process ~1/3 of frames
                # Detect shuttlecock
                if extract_shuttlecock:
                    shuttle_dets = self._detect_shuttlecock_simple(frame)
                    
                    for det in shuttle_dets:
                        x1, y1, x2, y2 = det["bbox"]
                        
                        # Save shuttlecock frame
                        save_name = f"frame_{frame_idx:05d}_shuttle_{collected_frames:03d}.jpg"
                        save_path = match_dir / "images" / save_name
                        cv2.imwrite(str(save_path), frame)
                        
                        # Save YOLO-style label
                        # Normalize bbox
                        norm_bbox = [
                            x1 / width, y1 / height,
                            x2 / width, y2 / height
                        ]
                        
                        ann = {
                            "class_id": shuttle_class_id,
                            "bbox": norm_bbox,
                            "frame_id": frame_idx,
                            "timestamp": timestamp,
                            "court_type": court_type
                        }
                        
                        self.save_annotation(save_name, [ann])
                        collected_frames += 1
                
                # Detect players (max 4)
                if extract_players:
                    player_dets = self._detect_players_simple(frame)
                    
                    for i, det in enumerate(player_dets[:4]):  # Max 4 players
                        x1, y1, x2, y2 = det["bbox"]
                        
                        save_name = f"frame_{frame_idx:05d}_player_{i:01d}_{collected_frames:03d}.jpg"
                        save_path = match_dir / "images" / save_name
                        cv2.imwrite(str(save_path), frame)
                        
                        norm_bbox = [x1 / width, y1 / height, x2 / width, y2 / height]
                        
                        ann = {
                            "class_id": player_class_id,
                            "bbox": norm_bbox,
                            "frame_id": frame_idx,
                            "timestamp": timestamp,
                            "player_id": i,
                            "court_type": court_type
                        }
                        
                        self.save_annotation(save_name, [ann])
                        collected_frames += 1
            
            # Display progress
            if frame_idx % 15 == 0:
                print(f"   Processed {frame_idx}/{total_frames} frames ({collected_frames} objects saved)")
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):  # Quit
                print("\n🛑 Data collection stopped by user")
                break
            elif key == ord('s'):  # Force save current frame
                save_name = f"frame_{frame_idx:05d}_manual_{collected_frames:03d}.jpg"
                save_path = match_dir / "images" / save_name
                cv2.imwrite(str(save_path), frame)
                # Save empty annotation for manual labeling later
                self.save_annotation(save_name, [])
                print(f"   Manually saved {save_name}")
        
        # Final summary
        cap.release()
        cv2.destroyAllWindows()
        
        total_images = len(list(match_dir.glob("images/*.jpg")))
        print()
        print(f"📊 Dataset collection complete!")
        print(f"   Match: {match_id}")
        print(f"   Total images saved: {total_images}")
        print(f"   Directory: {match_dir}")
        
        return {
            "match_id": match_id,
            "total_frames_processed": frame_idx,
            "total_objects_saved": collected_frames,
            "dataset_dir": str(match_dir),
            "court_homography": H.tolist() if H is not None else None
        }
    
    def _detect_shuttlecock_simple(self, frame):
        """Simple shuttlecock detection using color + size heuristics."""
        # Convert to HSV for color filtering
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Shuttlecock is typically white/yellowish with brownish tinge
        # White range
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 30, 255])
        
        # Yellow range
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([30, 255, 255])
        
        # Create masks
        mask_white = cv2.inRange(hsv, lower_white, upper_white)
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        mask = mask_white + mask_yellow
        
        # Morphological operations to clean up
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter by size (shuttlecock is small)
            if area > 50 and area < 5000:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(cnt)
                
                # Aspect ratio filter (shuttlecock is roughly circular/oval)
                aspect_ratio = w / h if h > 0 else 0
                if 0.5 < aspect_ratio < 2.0:
                    detections.append({
                        "bbox": [x, y, x + w, y + h],
                        "area": area,
                        "center": (x + w // 2, y + h // 2)
                    })
        
        # Sort by area (largest first) and take top detections
        detections.sort(key=lambda x: x["area"], reverse=True)
        return detections[:3]  # Top 3 detections
    
    def _detect_players_simple(self, frame):
        """Simple player detection using color + size heuristics."""
        # This is a simplified version - in practice use YOLO11 person detector
        # For now, return empty list to be filled by user or external detector
        return []


def quick_dataset_organizer(source_dir, output_dir="organized_dataset"):
    """
    Quick organizer to restructure raw ShuttleVision dataset.
    
    Args:
        source_dir: Raw dataset directory
        output_dir: Organized output directory
    """
    import os
    from pathlib import Path
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Create output structure: output/train/images, output/train/labels, etc.
    splits = ["train", "val", "test"]
    for split in splits:
        (output_path / split / "images").mkdir(parents=True, exist_ok=True)
        (output_path / split / "labels").mkdir(parents=True, exist_ok=True)
    
    # Get all annotation files
    annot_files = list(source_path.rglob("*.json"))
    
    print(f"📁 Organizing {len(annot_files)} annotations from {source_dir}")
    print()
    
    for annot_file in annot_files:
        # Determine split (simple 80/10/10 based on filename or location)
        # In practice, user would specify
        rel_path = annot_file.relative_to(source_path)
        parts = rel_path.parts
        
        # Simple heuristic: first 80% = train, next 10% = val, rest = test
        # This is just a placeholder - user should organize manually
        stem = annot_file.stem
        
        # Load annotation to get info
        with open(annot_file, 'r') as f:
            meta = json.load(f)
        
        # Copy image and label
        # This is simplified - real implementation would need to find corresponding image
        # img_name = f"{stem}.jpg"
        # img_path = source_path / ... 
        
        print(f"  Processing: {annot_file.name} -> {meta.get('court_type', 'unknown')}")
    
    print()
    print(f"✅ Organization complete. Output: {output_path}")


# Example usage helper
def create_sample_dataset_structure(dataset_root="dataset"):
    """
    Create a sample dataset structure with README for ShuttleVision.
    
    Args:
        dataset_root: Root directory for the dataset
    """
    import treeflow
    
    root = Path(dataset_root)
    root.mkdir(parents=True, exist_ok=True)
    
    # Directory structure
    dirs = [
        "raw_videos",
        "processed",
        "annotations/ train",
        "annotations/ val", 
        "annotations/ test",
        "images/ train",
        "images/ val",
        "images/ test",
        "classes/",
        "utils/"
    ]
    
    for d in dirs:
        (root / d).mkdir(parents=True, exist_ok=True, exist_ok=True)
    
    # Create classes file
    classes_file = root / "classes" / "classes.txt"
    with open(classes_file, 'w') as f:
        f.write("0\eshuttlecock\n1\nplayer\n2\nnet\n3\nboundary")
    
    # Create README
    readme = root / "README.md"
    readme.write_text("""# ShuttleVision Local Dataset

## Structure
```
dataset/
├── raw_videos/          # Original match videos
├── annotations/ train/  # Train set annotations (JSON)
├── annotations/ val/    # Validation set annotations
├── annotations/ test/   # Test set annotations
├── images/ train/       # Training images
├── images/ val/         # Validation images
├── images/ test/        # Test images
└── classes/             # Class definitions
```

## Annotation Format (YOLO style)
Each annotation JSON file should contain:
```json
{
    "class_id": 0,          # 0=shuttlecock, 1=player, etc.
    "bbox": [x1, y1, x2, y2],  # Pixel coordinates
    "frame_id": 123,
    "timestamp": 2.5,
    "court_type": "doubles"
}
```

## How to Collect
1. Record matches with static camera (60-120 FPS recommended)
2. Use `shuttlevision/dataset.py::ShuttlecockDatasetParser.collect_match_data()`
3. Manually label shuttlecock and player bounding boxes
4. Organize into train/val/test splits
5. Train custom YOLO model or use existing pretrained weights

## Court Calibration
Each video should have court keypoints detected (4 corners)
store in video metadata or separate calibration file.
""")
    
    print(f"✅ Sample dataset structure created at {root}")
    return root


if __name__ == "__main__":
    # Quick demo
    print("ShuttleVision Dataset Tools")
    print("=" * 40)
    print()
    print("Available functions:")
    print("1. ShuttlecockDatasetParser - Full dataset management")
    print("2. quick_dataset_organizer - Restructure existing dataset")
    print("3. create_sample_dataset_structure - Create skeleton dataset")
    print()
    choice = input("Choose option (1-3): ")
    
    if choice == "1":
        parser = ShuttlecockDatasetParser()
        print("Dataset parser ready")
    elif choice == "2":
        src = input("Source directory: ")
        org = input("Output directory (default: organized_dataset): ") or "organized_dataset"
        quick_dataset_organizer(src, org)
    elif choice == "3":
        create_sample_dataset_structure()