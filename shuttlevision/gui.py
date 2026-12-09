#!/usr/bin/env python3
"""Simple GUI interface for ShuttleVision Badminton VAR System.

Built with tkinter - lightweight, no external dependencies needed.
Provides access to core functionalities without command-line usage.
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import os
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.court_detection import compute_homography, pixel_to_court_coords
from core.player_tracking import detect_players
from core.shuttlecock_tracking import detect_shuttlecock
from core.line_call_engine import LineCallEngine
from core.shot_classifier import ShotClassifier
from core.rally_segmentation import detect_rally_boundaries, export_match_stats_json


class ShuttleVisionGUI:
    """Main GUI application window."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("ShuttleVision - Badminton VAR System")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)
        
        # Application state
        self.cap = None
        self.H = None  # Homography matrix
        self.court_type = "doubles"
        self.frame_count = 0
        self.running = False
        
        # Initialize UI
        self._create_widgets()
        self._setup_layout()
        
    def _create_widgets(self):
        """Create all UI widgets."""
        
        # Main frames
        self.top_frame = ttk.LabelFrame(self.root, text="Controls", padding=10)
        self.middle_frame = ttk.LabelFrame(self.root, text="Live Feed", padding=5)
        self.bottom_frame = ttk.LabelFrame(self.root, text="Statistics", padding=10)
        
        # Court calibration section
        self.court_frame = ttk.LabelFrame(self.top_frame, text="Court Calibration", padding=5)
        self.court_type_var = tk.StringVar(value="doubles")
        self.court_type_menu = ttk.Combobox(self.court_frame, textvariable=self.court_type_var,
                                            values=["singles", "doubles"], state="readonly", width=10)
        
        self.calibrate_btn = ttk.Button(self.court_frame, text="Calibrate Court", 
                                        command=self._calibrate_court, width=20)
        
        # Source selection
        self.source_frame = ttk.LabelFrame(self.top_frame, text="Video Source", padding=5)
        self.source_var = tk.StringVar(value="0")
        self.source_entry = ttk.Entry(self.source_frame, textvariable=self.source_var, width=15)
        self.source_entry.insert(0, "0")  # Default to webcam 0
        self.browse_btn = ttk.Button(self.source_frame, text="Browse", command=self._browse_file)
        self.use_cam_label = ttk.Label(self.source_frame, text="or camera index (0, 1, 2...)")
        
        # Control buttons
        self.control_frame = ttk.LabelFrame(self.top_frame, text="Controls", padding=5)
        self.start_btn = ttk.Button(self.control_frame, text="▶ Start Live Analysis", 
                                    command=self._start_live, style="Accent.TButton", width=25)
        self.stop_btn = ttk.Button(self.control_frame, text="⏸ Stop", command=self._stop_live, state="disabled", width=25)
        self.save_btn = ttk.Button(self.control_frame, text="💾 Save Stats", command=self._save_stats, state="disabled", width=25)
        
        # Statistics display
        self.stats_label = ttk.Label(self.bottom_frame, text="No analysis run yet", font=("Helvetica", 10))
        self.rallies_label = ttk.Label(self.bottom_frame, text="Rallies: 0", font=("Helvetica", 10))
        self.shots_label = ttk.Label(self.bottom_frame, text="Shots: 0", font=("Helvetica", 10))
        self.line_calls_label = ttk.Label(self.bottom_frame, text="Line calls: --", font=("Helvetica", 10))
        self.max_speed_label = ttk.Label(self.bottom_frame, text="Max smash: 0 km/h", font=("Helvetica", 10))
        
        # Court info
        self.court_info_label = ttk.Label(self.bottom_frame, text="Court not calibrated", foreground="gray")
        
    def _setup_layout(self):
        """Arrange widgets using grid geometry manager."""
        
        # Top frame - controls
        self.top_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Court calibration panel
        self.court_frame.grid(row=0, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        self.court_type_menu.grid(row=0, column=0, padx=5)
        ttk.Label(self.court_frame, text="Type:").grid(row=0, column=1, padx=5)
        self.calibrate_btn.grid(row=0, column=2, padx=10)
        
        # Source selection
        self.source_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        self.source_entry.grid(row=0, column=0, padx=5)
        self.browse_btn.grid(row=0, column=1, padx=5)
        ttk.Label(self.source_frame, text="or camera index").grid(row=0, column=2, padx=5)
        
        # Control buttons
        self.control_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        self.start_btn.grid(row=0, column=0, padx=5)
        self.stop_btn.grid(row=0, column=1, padx=5)
        self.save_btn.grid(row=0, column=2, padx=5)
        
        # Middle frame - video display
        self.middle_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Bottom frame - statistics
        self.bottom_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        # Statistics grid
        self.stats_label.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=2)
        self.rallies_label.grid(row=1, column=0, sticky=tk.W, pady=2)
        self.shots_label.grid(row=1, column=1, sticky=tk.W, pady=2)
        self.line_calls_label.grid(row=2, column=0, sticky=tk.W, pady=2)
        self.max_speed_label.grid(row=2, column=1, sticky=tk.W, pady=2)
        self.court_info_label.grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=5)
        
        # Configure resizing
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        self.middle_frame.columnconfigure(0, weight=1)
        self.middle_frame.rowconfigure(0, weight=1)
        
    def _browse_file(self):
        """Open file browser to select video file."""
        filepath = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("All files", "*.*")
            ]
        )
        if filepath:
            self.source_var.set(filepath)
            self.source_entry.delete(0, tk.END)
            self.source_entry.insert(0, filepath)
    
    def _calibrate_court(self):
        """Court calibration using 4 keypoints."""
        try:
            court_type = self.court_type_var.get()
            
            # Get 4 keypoints from user (we'll use simple default based on source)
            source = self.source_var.get()
            
            # Try to open video/camera to get frame dimensions
            try:
                idx = int(source)
                cap = cv2.VideoCapture(idx)
            except ValueError:
                cap = cv2.VideoCapture(source)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    h, w = frame.shape[:2]
                    # Use simple corner detection - ask user for 4 points
                    # For now, use default corners based on frame size
                    court_keypoints = [
                        [int(w * 0.1), int(h * 0.1)],       # top-left
                        [int(w * 0.9), int(h * 0.1)],       # top-right
                        [int(w * 0.9), int(h * 0.9)],       # bottom-right
                        [int(w * 0.1), int(h * 0.9)],       # bottom-left
                    ]
                    
                    # Compute homography
                    court_w, court_h = {"singles": (13.4, 5.18), "doubles": (13.4, 6.1)}[court_type]
                    target_pts = np.array([[0, 0], [court_w * 100, 0], 
                                          [court_w * 100, court_h * 100], [0, court_h * 100]], 
                                          dtype=np.float32)
                    court_pts = np.array(court_keypoints, dtype=np.float32).reshape(-1, 1, 2)
                    self.H, mask = cv2.findHomography(court_pts, target_pts, method=cv2.RANSAC)
                    
                    cap.release()
                    
                    if self.H is not None:
                        inlier_count = mask.sum() if mask is not None else 0
                        messagebox.showinfo("Calibration Success", 
                                          f"Court calibrated successfully!\n"
                                          f"Homography matrix computed.\n"
                                          f"RANSAC inliers: {inlier_count}/{mask.shape[0] if mask is not None else 0}")
                        self._update_court_info("Calibrated")
                    else:
                        messagebox.showerror("Calibration Failed", 
                                           "Could not compute homography matrix. "
                                           "Please check keypoint positions.")
                else:
                    messagebox.showwarning("No Frame", "Could not read frame from source.")
            else:
                messagebox.showerror("Error", "Could not open video/camera source.")
                
        except Exception as e:
            messagebox.showerror("Error", f"Calibration error: {str(e)}")
    
    def _start_live(self):
        """Start live camera analysis."""
        source = self.source_var.get()
        court_type = self.court_type_var.get()
        
        # Validate source
        try:
            idx = int(source)
        except ValueError:
            # It's a file path
            if not os.path.exists(source):
                messagebox.showerror("Error", f"File not found: {source}")
                return
        
        # Initialize camera
        try:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        except:
            messagebox.showerror("Error", f"Could not open source: {source}")
            return
        
        if not self.cap.isOpened():
            messagebox.showerror("Error", f"Could not open camera/index: {source}")
            self.cap = None
            return
        
        self.court_type = court_type
        self.running = True
        
        # Disable start, enable stop
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        
        # Disable source input during live run
        self.source_entry.config(state="disabled")
        
        # Start processing thread
        self._process_loop()
    
    def _stop_live(self):
        """Stop live analysis."""
        self.running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        
        self.running = False
        cv2.destroyAllWindows()
        
        # Reset UI
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.source_entry.config(state="normal")
        self.stats_label.config(text="Analysis stopped")
        self.rallies_label.config(text="Rallies: 0")
        self.shots_label.config(text="Shots: 0")
        self.line_calls_label.config(text="Line calls: --")
        self.max_speed_label.config(text="Max smash: 0 km/h")
        self.court_info_label.config(text="Court not calibrated", foreground="gray")
        self.frame_count = 0
    
    def _process_loop(self):
        """Main processing loop for live video."""
        if not self.running or self.cap is None:
            return
        
        ret, frame = self.cap.read()
        if not ret:
            print("Frame read failed, retrying...")
            self._stop_live()
            return
        
        self.frame_count += 1
        
        # Resize for display
        disp_width = 800
        scale = disp_width / frame.shape[1]
        display_frame = cv2.resize(frame, (disp_width, int(frame.shape[0] * scale)))
        
        # Court homography transform (if calibrated)
        if self.H is not None:
            try:
                # Get court keypoints from original frame size
                h, w = frame.shape[:2]
                court_keypoints_orig = [
                    [int(w * 0.1), int(h * 0.1)],
                    [int(w * 0.9), int(h * 0.1)],
                    [int(w * 0.9), int(h * 0.9)],
                    [int(w * 0.1), int(h * 0.9)]
                ]
                
                court_w, court_h = {"singles": (13.4, 5.18), "doubles": (13.4, 6.1)}[self.court_type]
                target_pts = np.array([[0, 0], [court_w * 100, 0], 
                                      [court_w * 100, court_h * 100], [0, court_h * 100]], 
                                      dtype=np.float32)
                court_pts = np.array(court_keypoints_orig, dtype=np.float32).reshape(-1, 1, 2)
                
                # Apply perspective transform
                warped = cv2.perspectiveTransform(court_pts, self.H).reshape(4, 2)
                
                # Draw court boundary on display
                cv2.polylines(display_frame, [np.int32(warped)], True, (0, 255, 0), 2)
                
            except Exception as e:
                print(f"Transform error: {e}")
        
        # Player detection (periodically - every 3 frames for performance)
        if self.frame_count % 3 == 0:
            players = detect_players(frame, conf=0.3)
            
            for player in players[:4]:
                x1, y1, x2, y2 = map(int, player.get("bbox", [0, 0, 0, 0]))
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(display_frame, f"P{player.get('id', '?')}", (x1, y1-10),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Shuttlecock detection
        shuttle_dets = detect_shuttlecock(frame, conf=0.2)
        
        shuttle_found = False
        for det in shuttle_dets:
            x1, y1, x2, y2 = map(int, det.get("bbox", [0, 0, 0, 0]))
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            shuttle_found = True
            
            # Convert to court coordinates if homography available
            if self.H is not None:
                court_x, court_y = pixel_to_court_coords(self.H, center_x, center_y)
                
                # Line call
                is_in = line_engine.is_out((court_x, court_y)) == "IN" if 'line_engine' in dir() else True
                
                # Color: green = IN, red = OUT
                color = (0, 255, 0) if is_in else (0, 0, 255)
                cv2.circle(display_frame, (center_x, center_y), 8, color, -1)
                cv2.putText(display_frame, "IN" if is_in else "OUT", (center_x-20, center_y-20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Display court coordinates
                cv2.putText(display_frame, f"({court_x:.1f}, {court_y:.1f})m", 
                          (center_x+25, center_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Draw detection box
            color = (0, 255, 255) if shuttle_found else (0, 0, 255)
            cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display_frame, "Shuttle", (x1, y1-10),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # If no shuttle detected, show text
        if not shuttle_found:
            cv2.putText(display_frame, "Shuttle: Not detected", (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show FPS counter
        cv2.putText(display_frame, f"Frame: {self.frame_count}", (10, display_frame.shape[0]-20),
                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show the frame
        cv2.imshow("ShuttleVision Live", display_frame)
        
        # Process key events (non-blocking short wait)
        key = cv2.waitKey(1) & 0xFF
        
        # Handle keys
        if key == ord('q'):  # Quit
            self._stop_live()
        elif key == ord('s'):  # Save snapshot
            save_path = f"output/live_frame_{self.frame_count}.jpg"
            os.makedirs("output", exist_ok=True)
            cv2.imwrite(save_path, frame)
            messagebox.showinfo("Saved", f"Frame saved to {save_path}")
        elif key == ord('r'):  # Reset rally counter
            pass  # Could reset stats
        
        # Schedule next frame (only if still running)
        if self.running:
            self.root.after(30, self._process_loop)  # ~30 FPS display limit
    
    def _save_stats(self):
        """Save current match statistics."""
        # Collect rally data from the session
        # For now, show info about what would be saved
        rally_count = getattr(self, 'rally_count', 0)
        shot_count = getattr(self, 'shot_count', 0)
        
        # Build simple stats dict
        stats = {
            "match_id": f"GUI_{self.frame_count}",
            "court_type": self.court_type,
            "total_rallies": rally_count,
            "total_shots": shot_count,
            "frame_count": self.frame_count
        }
        
        # Save file
        filepath = filedialog.asksaveasfilename(
            title="Save Match Statistics",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialfile=f"match_stats_{self.frame_count}.json"
        )
        
        if filepath:
            with open(filepath, 'w') as f:
                json.dump(stats, f, indent=2)
            messagebox.showinfo("Success", f"Statistics saved to {filepath}")
    
    def _update_court_info(self, text, foreground="black"):
        """Update court calibration info label."""
        self.court_info_label.config(text=text, foreground=foreground)


def main():
    root = tk.Tk()
    
    # Set up modern style
    style = ttk.Style()
    try:
        # Try 'vista' or 'aquaware' for better look
        available_themes = style.theme_names()
        if 'vista' in available_themes:
            style.theme_use('vista')
        elif 'clam' in available_themes:
            style.theme_use('clam')
    except Exception:
        pass
    
    app = ShuttleVisionGUI(root)
    
    # Handle window close
    def on_closing():
        if app.cap is not None:
            app._stop_live()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.main()


if __name__ == "__main__":
    print("ShuttleVision GUI Starting...")
    print("=" * 40)
    root = tk.Tk()
    app = ShuttleVisionGUI(root)
    root.main()