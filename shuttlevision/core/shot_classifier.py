"""Shot Classifier - Klasifikasi jenis pukulan berdasarkan pose dan lintasan shuttlecock"""

import numpy as np


class ShotClassifier:
    def __init__(self):
        # Shot type definitions based on pose features and shuttlecock trajectory
        self.shot_types = {
            "service": {
                "description": "Start of rally, underhand pukulan",
                "key_features": ["underhand motion", "low shuttlecock trajectory"],
            },
            "clear_lob": {
                "description": "High clear ke belakang lapangan",
                "key_features": ["high upward trajectory", "long distance"],
            },
            "drop_shot": {
                "description": "Lunak ke depan, lantai singkat",
                "key_features": ["decelerating sharply", "steep but short angle"],
            },
            "smash": {
                "description": "Pukulan keras ke bawah",
                "key_features": ["fastest speed", "downward angle > 30°", "high smash height"],
            },
            "drive": {
                "description": "Pukulan horizontal cepat",
                "key_features": ["medium speed", "horizontal trajectory"],
            },
            "netting": {
                "description": "Sentuhan ke net",
                "key_features": ["slow speed", "tumbling/shuttling motion"],
            },
        }
    
    def classify(self, pose_keypoints, shuttlecock_trajectory, player_position):
        """
        Klasifikasi jenis shot berdasarkan pose dan trajectory.
        
        Args:
            pose_keypoints: YOLO11-Pose keypoints [n, 2, 3] (x, y, visibility)
            shuttlecock_trajectory: Dictionary with direction, speed, angle
            player_position: (x, y) court coordinates of player
            
        Returns:
            shot_type: String name of classified shot
            confidence: Float confidence score
        """
        # Extract features from pose
        # Key pose landmarks for shot classification
        # shoulder, elbow, wrist, hip, knee, ankle
        
        # Determine swing direction and type
        swing_direction = self._determine_swing_direction(pose_keypoints)
        shuttle_speed = shuttlecock_trajectory.get("speed_kmh", 0)
        shuttle_angle = shuttlecock_trajectory.get("angle", 0)
        
        # Classification logic
        # 1. Smash: fast downward angle
        if shuttle_speed > 200 and shuttle_angle < -30:
            return "smash", 0.92
        
        # 2. Clear/Lob: high upward trajectory
        if shuttle_angle > 30 and shuttle_speed < 150:
            return "clear_lob", 0.85
        
        # 3. Drop shot: slow, falling sharply near net
        if shuttle_speed < 100 and shuttle_angle < -45:
            return "drop_shot", 0.78
        
        # 4. Service: specific pose at service time
        if self._is_service_pose(pose_keypoints):
            return "service", 0.88
        
        # 5. Drive: medium speed, horizontal
        if 100 <= shuttle_speed <= 200 and abs(shuttle_angle) < 15:
            return "drive", 0.72
        
        # 6. Netting: very slow, tumbling
        if shuttle_speed < 50:
            return "netting", 0.65
        
        # Default
        return "clear_lob", 0.5
    
    def _determine_swing_direction(self, keypoints):
        """Determine swing direction from pose keypoints."""
        if keypoints is None:
            return "unknown"
        
        # Get wrist and shoulder positions
        # keypoints format: [n, 2, 3] or [n, 3] depending on model
        try:
            # Simplified: check relative positions
            # wrist vs shoulder height and position
            return "downward"  # placeholder
        except (IndexError, TypeError):
            return "unknown"
    
    def _is_service_pose(self, keypoints):
        """Check if pose matches service position."""
        if keypoints is None:
            return False
        # Service pose: racket back, non-racket arm forward, shuttle at waist height
        # Simplified check
        return False