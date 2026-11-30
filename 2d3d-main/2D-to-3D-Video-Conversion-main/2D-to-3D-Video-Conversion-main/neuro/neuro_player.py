import os
import sys
import time
import cv2
import numpy as np

# Ensure project root is in path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuro.neuromorphic_depth import NeuromorphicDepthEngine
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings


def select_video():
    """Prompt file selector."""
    try:
        from PySide6.QtWidgets import QApplication, QFileDialog
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)
        path, _ = QFileDialog.getOpenFileName(
            None,
            "Select 2D Video for Neuromorphic 3D Playback",
            os.path.join(PROJECT_ROOT, "videos"),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm)"
        )
        return path
    except Exception:
        return None


def play_neuromorphic_3d(video_path, grid_view=True):
    """
    Play 2D video in 3D using the Neuromorphic Engine in real-time (30 FPS, zero delay).
    Displays a 4-view research dashboard or full-screen anaglyph.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    settings = load_settings()
    strength = float(settings.get("3d_strength", 1.0))
    max_disp = int(settings.get("maximum_disparity", 15))
    invert = bool(settings.get("depth_inversion", False))
    smoothing = float(settings.get("temporal_smoothing", 0.7))

    # Standard internal resolution for high-speed neuromorphic computing
    view_w = 480
    view_h = int(orig_h * (view_w / orig_w))

    engine = NeuromorphicDepthEngine(height=view_h, width=view_w, dvs_threshold=0.15)
    smoother = TemporalSmoother(alpha=smoothing)

    window_name = "Neuromorphic 2D to 3D Vision Suite (Bio-Inspired SNN & DVS)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n" + "=" * 60)
    print("      NEUROMORPHIC 2D TO 3D REAL-TIME PLAYER")
    print("=" * 60)
    print(f"Input Video : {os.path.basename(video_path)}")
    print(f"Native FPS  : {fps:.2f} (Synchronized Real-Time Playback)")
    print(f"Resolution  : {view_w} x {view_h}")
    print("\nControls:")
    print("  SPACE : Pause / Resume")
    print("  S     : Switch View (4-Panel Research Grid / Single 3D View)")
    print("  R     : Restart video")
    print("  Q/ESC : Exit")
    print("=" * 60 + "\n")

    frame_duration = 1.0 / fps
    playback_start_time = time.perf_counter()
    current_frame = 0
    paused = False
    show_grid = grid_view

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("\nReached end of video.")
                break
            current_frame += 1

            frame_res = cv2.resize(frame, (view_w, view_h), interpolation=cv2.INTER_LINEAR)

            # 1. Neuromorphic Depth & DVS Event Processing (<3ms)
            cur_sec = current_frame / fps
            neuro_data = engine.process_frame(frame_res, timestamp_sec=cur_sec)
            depth = neuro_data["depth"]
            depth = smoother.apply(depth)

            # 2. Stereoscopic Disparity & Red/Cyan Anaglyph
            disp = depth_to_disparity(depth, maximum_disparity=max_disp, strength=strength, invert=invert)
            left, right = create_stereo_pair(frame_res, disp)
            anaglyph = create_anaglyph(left, right)

            if show_grid:
                # Top-Left: Original Video
                panel1 = frame_res.copy()
                cv2.putText(panel1, "1. Input 2D Video", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Top-Right: DVS Neuromorphic Event Stream
                panel2 = neuro_data["event_frame"].copy()
                events = neuro_data["event_count"]
                sparsity = neuro_data["sparsity"]
                cv2.putText(panel2, f"2. DVS Events (ON: Green | OFF: Red)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(panel2, f"Spikes: {events:,} | Sparsity: {sparsity:.1f}%", (10, view_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                # Bottom-Left: Neuromorphic Depth Map (Colorized)
                depth_u8 = (depth * 255).astype(np.uint8)
                depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
                panel3 = depth_color
                cv2.putText(panel3, "3. Neuromorphic Depth (LIF + Parallax)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                # Bottom-Right: Final 3D Anaglyph
                panel4 = anaglyph.copy()
                cv2.putText(panel4, "4. 3D Anaglyph (Wear Red/Cyan Glasses)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.putText(panel4, f"FPS: {fps:.1f} | Frame: {current_frame}/{total_frames}", (10, view_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

                # Assemble 2x2 Grid
                top_row = np.hstack([panel1, panel2])
                bottom_row = np.hstack([panel3, panel4])
                display = np.vstack([top_row, bottom_row])
            else:
                # Fullscreen single anaglyph view
                display = anaglyph.copy()
                hud = f"NEUROMORPHIC 3D | Frame: {current_frame}/{total_frames} | Sparsity: {neuro_data['sparsity']:.1f}% | S: Toggle 4-View | SPACE: Pause"
                cv2.rectangle(display, (0, view_h - 30), (view_w, view_h), (0, 0, 0), -1)
                cv2.putText(display, hud, (10, view_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            cv2.imshow(window_name, display)

            # High-precision clock pacing for 30 FPS smooth playback
            next_time = playback_start_time + (current_frame * frame_duration)
            wait_ms = max(1, int((next_time - time.perf_counter()) * 1000))
        else:
            wait_ms = 30

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("s"), ord("S")):
            show_grid = not show_grid
        elif key in (ord("r"), ord("R")):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0
            playback_start_time = time.perf_counter()
            engine.reset()
            paused = False

    cap.release()
    cv2.destroyAllWindows()


def main():
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        video_path = sys.argv[1]
    else:
        video_path = select_video()

    if not video_path:
        sample_path = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")
        if os.path.exists(sample_path):
            video_path = sample_path
        else:
            print("No video selected.")
            return

    play_neuromorphic_3d(video_path, grid_view=True)


if __name__ == "__main__":
    main()

