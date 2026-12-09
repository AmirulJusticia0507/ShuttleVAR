"""Rally Segmentation & Match Statistics Export"""

import json
import csv
import time
from collections import defaultdict


def detect_rally_boundaries(shuttlecock_detections, min_rally_duration=0.5, max_gap=2.0):
    """
    Detect rally boundaries from shuttlecock detection timeline.
    
    A rally starts when shuttlecock is continuously detected above a threshold
    and ends when shuttlecock is not detected for more than max_gap seconds
    or after min_rally_duration minimum rally length.
    
    Args:
        shuttlecock_detections: List of dicts with 'frame', 'timestamp', 'confidence'
        min_rally_duration: Minimum rally duration in seconds (default: 0.5s)
        max_gap: Maximum gap between shuttlecock detections in seconds (default: 2.0s)
    
    Returns:
        List of rally dicts: {rally_id, start_frame, end_frame, start_time, end_time,
                               duration_sec, total_shots, end_reason, winner_side}
    """
    if not shuttlecock_detections:
        return []
    
    # Sort by timestamp
    sorted_dets = sorted(shuttlecock_detections, key=lambda x: x["timestamp"])
    
    rallies = []
    rally_id = 1
    i = 0
    
    while i < len(sorted_dets):
        rally_start = i
        
        # Find end of this rally period (continuous detection)
        while i + 1 < len(sorted_dets):
            gap = sorted_dets[i + 1]["timestamp"] - sorted_dets[i]["timestamp"]
            if gap <= max_gap:
                i += 1
            else:
                break
        
        rally_end = i
        rally_duration = sorted_dets[rally_end]["timestamp"] - sorted_dets[rally_start]["timestamp"]
        
        # Check minimum rally duration
        if rally_duration < min_rally_duration:
            # Skip this period, move to next
            i += 1
            continue
        
        # Count shots in this rally (unique frame groups)
        shots_in_rally = rally_end - rally_start + 1
        
        # Determine end reason and winner
        end_reason = "LINE_CALL_IN"  # default
        winner_side = "near"
        
        # Look at the last few detections to determine end reason
        last_dets = sorted_dets[rally_start:rally_end + 1]
        if len(last_dets) > 1:
            # Check if last detection indicates out/fault
            last_conf = last_dets[-1]["confidence"]
            if last_conf < 0.3:
                end_reason = "LINE_CALL_OUT"
                winner_side = "far"
        
        rally = {
            "rally_id": rally_id,
            "start_frame": sorted_dets[rally_start]["frame"],
            "end_frame": sorted_dets[rally_end]["frame"],
            "start_time": round(sorted_dets[rally_start]["timestamp"], 2),
            "end_time": round(sorted_dets[rally_end]["timestamp"], 2),
            "duration_sec": round(rally_duration, 2),
            "total_shots": shots_in_rally,
            "end_reason": end_reason,
            "winner_side": winner_side,
        }
        
        rallies.append(rally)
        rally_id += 1
        i += 1
    
    return rallies


export_json_path = None


def export_match_stats_json(rallies, match_id="MATCH_001", court_type="doubles", output_path="output/match_stats.json"):
    """
    Export match statistics to JSON file.
    
    Args:
        rallies: List of rally dicts
        match_id: Match identifier
        court_type: "singles" or "doubles"
        output_path: Output file path
    """
    # Compute statistics
    total_rallies = len(rallies)
    total_shots = sum(r["total_shots"] for r in rallies)
    total_duration = sum(r["duration_sec"] for r in rallies)
    
    # End reason distribution
    end_reasons = defaultdict(int)
    for r in rallies:
        end_reasons[r["end_reason"]] += 1
    
    # Winner side distribution
    winner_sides = defaultdict(int)
    for r in rallies:
        winner_sides[r["winner_side"]] += 1
    
    # Max smash speed
    all_speeds = [r.get("max_smash_speed_kmh", 0) for r in rallies if r.get("max_smash_speed_kmh")]
    max_smash = max(all_speeds) if all_speeds else 0
    
    # Landing coordinate distribution
    landing_areas = defaultdict(int)
    for r in rallies:
        area = r.get("landing_area", "unknown")
        landing_areas[area] += 1
    
    stats = {
        "match_id": match_id,
        "court_type": court_type,
        "total_rallies": total_rallies,
        "total_shots": total_shots,
        "total_duration_sec": round(total_duration, 2),
        "rallies": rallies,
        "summary": {
            "avg_rally_duration_sec": round(total_duration / total_rallies, 2) if total_rallies > 0 else 0,
            "avg_shots_per_rally": round(total_shots / total_rallies, 2) if total_rallies > 0 else 0,
            "end_reason_distribution": dict(end_reasons),
            "winner_side_distribution": dict(winner_sides),
            "max_smash_speed_kmh": max_smash,
        }
    }
    
    # Ensure output directory exists
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"Match stats exported to {output_path}")
    return stats


export_csv_path = None


def export_match_stats_csv(rallies, output_path="output/match_stats.csv"):
    """
    Export match statistics to CSV file.
    
    Args:
        rallies: List of rally dicts
        output_path: Output file path
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rally_id", "duration_sec", "total_shots", "end_reason", "winner_side"])
        for r in rallies:
            writer.writerow([
                r["rally_id"],
                r["duration_sec"],
                r["total_shots"],
                r["end_reason"],
                r["winner_side"],
            ])
    
    print(f"Match stats CSV exported to {output_path}")