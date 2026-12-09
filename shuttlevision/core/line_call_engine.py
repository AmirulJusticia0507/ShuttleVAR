"""Line Call Engine - IN/OUT determination based on homography-projected lines"""

import numpy as np

# Court line positions in meters (BWF standard)
# For doubles court: 13.4m × 6.1m
# Line positions (simplified):
#   baseline: y = 0 (back line)
#   sideline: x = 0 and x = 13.4 (side lines)
#   service line: y = 1.98 (for doubles serve)

# Line call thresholds - margin in meters from line
LINE_MARGIN = 0.15  # 15cm margin for line call


class LineCallEngine:
    def __init__(self, homography_matrix, court_type="doubles"):
        self.H = homography_matrix
        self.court_type = court_type
        self.court_w, self.court_h = {
            "singles": (13.4, 5.18),
            "doubles": (13.4, 6.1),
        }[court_type]
    
    def is_out(self, landing_coord_m):
        """
        Determine if landing point is OUT of bounds.
        
        Args:
            landing_coord_m: (x, y) in meters on court coordinate system
            
        Returns:
            "IN" if within bounds, "OUT" if outside
        """
        x, y = landing_coord_m
        
        # Court boundaries (meters)
        # x: 0 to court_w (long side)
        # y: 0 to court_h (short side, from baseline)
        
        # For doubles: sidelines at x=0 and x=court_w
        # baseline at y=0, service line at y=1.98, back of court at y=court_h
        
        is_within_x = 0 <= x <= self.court_w
        is_within_y = 0 <= y <= self.court_h
        
        if is_within_x and is_within_y:
            # Check if landing is close to any line (within margin)
            # Check distance to nearest line
            dist_to_nearest_line = min(
                x,                          # distance to left sideline
                self.court_w - x,          # distance to right sideline
                y,                          # distance to baseline
                self.court_h - y,          # distance to back of court
            )
            
            if dist_to_nearest_line < LINE_MARGIN:
                return "OUT"  # Landing close to line = OUT (conservative)
            else:
                return "IN"   # Landing away from line = IN
        else:
            return "OUT"  # Outside court boundaries
    
    def classify_landing_area(self, landing_coord_m):
        """
        Classify landing area of shuttlecock.
        
        Args:
            landing_coord_m: (x, y) in meters
            
        Returns:
            Area description string
        """
        x, y = landing_coord_m
        
        # Divide court into zones
        x_zone = "center"
        if x < self.court_w * 0.33:
            x_zone = "left"
        elif x > self.court_w * 0.67:
            x_zone = "right"
        
        y_zone = "back"
        if y < self.court_h * 0.33:
            y_zone = "front"
        elif y > self.court_h * 0.67:
            y_zone = "back-long"
        
        return f"{x_zone}/{y_zone}"