import sys
import os
import time
import cv2
import numpy as np

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from PySide6.QtWidgets import QApplication, QFileDialog

from core.depth_estimator import DepthEstimator
from core.realtime_depth import RealTimeDepthEngine
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings
from core.converter import convert_2d_to_3d_video


def play_online_realtime_3d(video_path, settings):
    """
    Online Real-Time 2D to 3D Conversion & Playback.
    Converts 2D video to 3D on-the-fly at 30 FPS with ZERO delay (no pre-conversion needed).
    Uses high-speed geometric perspective and edge-saliency depth rendering (<5ms).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if total_frames > 0 else 0

    # Processing resolution for real-time 30 FPS performance
    proc_w = min(width, 640)
    proc_h = int(height * (proc_w / width))

    engine = RealTimeDepthEngine(proc_h, proc_w)
    smoother = TemporalSmoother(alpha=float(settings.get("temporal_smoothing", 0.7)))
    strength = float(settings.get("3d_strength", 1.0))
    max_disp = int(settings.get("maximum_disparity", 15))
    invert = bool(settings.get("depth_inversion", False))

    window_name = "Online Real-Time 3D Player (30 FPS, Zero Delay)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n" + "=" * 55)
    print("      ONLINE REAL-TIME 3D PLAYBACK (ZERO DELAY)")
    print("=" * 55)
    print(f"File       : {os.path.basename(video_path)}")
    print(f"Resolution : {proc_w} x {proc_h} (Native: {width} x {height})")
    print(f"Framerate  : {fps:.2f} FPS (Real-Time)")
    print("\nControls:")
    print("  SPACE       : Pause / Resume")
    print("  R           : Restart from beginning")
    print("  Q / ESC     : Exit player")
    print("=" * 55 + "\n")

    frame_duration = 1.0 / fps
    playback_start_time = time.perf_counter()
    current_frame = 0
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("\nEnd of video reached.")
                break

            current_frame += 1

            # Fast resize
            frame_small = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_LINEAR)

            # Online Real-time depth (<5ms)
            depth = engine.estimate(frame_small)
            depth = smoother.apply(depth)

            # Stereo disparity and red/cyan anaglyph
            disp = depth_to_disparity(depth, maximum_disparity=max_disp, strength=strength, invert=invert)
            left, right = create_stereo_pair(frame_small, disp)
            anaglyph = create_anaglyph(left, right)

            # Status HUD
            cur_sec = current_frame / fps
            hud = f"ONLINE 3D [{format_time(cur_sec)}/{format_time(duration)}] FPS: {fps:.1f} | SPACE: Pause | Q: Quit"
            cv2.rectangle(anaglyph, (0, proc_h - 28), (proc_w, proc_h), (0, 0, 0), -1)
            cv2.putText(anaglyph, hud, (10, proc_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            cv2.imshow(window_name, anaglyph)

            # Clock sync
            next_time = playback_start_time + (current_frame * frame_duration)
            remaining = next_time - time.perf_counter()
            wait_ms = max(1, int(remaining * 1000)) if remaining > 0 else 1
        else:
            wait_ms = 30

        key = cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("r"), ord("R")):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame = 0
            playback_start_time = time.perf_counter()
            paused = False

    cap.release()
    cv2.destroyAllWindows()


def select_video():
    """Open a file selection window."""
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    video_path, _ = QFileDialog.getOpenFileName(
        None,
        "Select Video (2D or Converted 3D)",
        os.path.join(PROJECT_ROOT, "videos"),
        "Video Files (*.mp4 *.avi *.mov *.mkv *.webm)"
    )

    return video_path


def format_time(seconds):
    """Format seconds into MM:SS format."""
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def play_converted_video(video_path):
    """
    Play a pre-converted 3D video at true native FPS without delay or stutter.
    Uses high-precision clock synchronization to guarantee smooth playback.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if total_frames > 0 else 0

    window_name = "3D Video Player (Red/Cyan Anaglyph)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\n" + "=" * 50)
    print("      SMOOTH 3D VIDEO PLAYBACK")
    print("=" * 50)
    print(f"File     : {os.path.basename(video_path)}")
    print(f"Resolution: {width} x {height}")
    print(f"FPS      : {fps:.2f} (Synchronized)")
    print(f"Duration : {format_time(duration)} ({total_frames} frames)")
    print("\nControls:")
    print("  SPACE       : Pause / Resume")
    print("  LEFT / A    : Rewind 5 seconds")
    print("  RIGHT / D   : Fast-forward 5 seconds")
    print("  R           : Restart from beginning")
    print("  O           : Open in Default Media Player (VLC/Windows Player)")
    print("  Q / ESC     : Exit player")
    print("=" * 50 + "\n")

    frame_duration = 1.0 / fps
    paused = False
    current_frame_idx = 0

    # Timing reference
    playback_start_time = time.perf_counter()
    paused_start_time = 0

    while True:
        if not paused:
            # Check timing against high-precision clock
            now = time.perf_counter()
            elapsed_playback = now - playback_start_time
            target_frame_idx = int(elapsed_playback * fps)

            # If behind target frame (e.g. slight lag), catch up
            if target_frame_idx > current_frame_idx + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame_idx)
                current_frame_idx = target_frame_idx

            ret, frame = cap.read()
            if not ret or frame is None:
                # Video reached end: loop or pause
                print("\nReached end of video. Press 'R' to replay or 'Q' to quit.")
                paused = True
                current_frame_idx = total_frames
                continue

            current_frame_idx += 1

            # Render lightweight HUD
            display_frame = frame.copy()
            cur_time_sec = current_frame_idx / fps
            hud_text = f"[{format_time(cur_time_sec)} / {format_time(duration)}]  FPS: {fps:.1f}  (SPACE: Pause | R: Replay | Q: Quit)"
            
            # Subtle background banner for text
            cv2.rectangle(display_frame, (0, height - 35), (width, height), (0, 0, 0), -1)
            cv2.putText(
                display_frame,
                hud_text,
                (15, height - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.imshow(window_name, display_frame)

            # Calculate remaining time to sleep for accurate frame pacing
            next_frame_time = playback_start_time + (current_frame_idx * frame_duration)
            remaining_sec = next_frame_time - time.perf_counter()
            wait_ms = max(1, int(remaining_sec * 1000)) if remaining_sec > 0 else 1

        else:
            # Paused mode: wait for key
            wait_ms = 30

        key = cv2.waitKey(wait_ms) & 0xFF

        if key in (ord("q"), ord("Q"), 27):  # Q or ESC
            break

        elif key == ord(" "):  # SPACE: Pause / Resume
            paused = not paused
            if paused:
                paused_start_time = time.perf_counter()
                print("Paused.")
            else:
                pause_duration = time.perf_counter() - paused_start_time
                playback_start_time += pause_duration
                # If was at end, restart
                if current_frame_idx >= total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    current_frame_idx = 0
                    playback_start_time = time.perf_counter()
                print("Resumed.")

        elif key in (ord("r"), ord("R")):  # R: Restart
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            current_frame_idx = 0
            playback_start_time = time.perf_counter()
            paused = False
            print("Restarting playback from beginning.")

        elif key in (ord("a"), ord("A"), 81, 2424832):  # Rewind 5s
            target_sec = max(0, (current_frame_idx / fps) - 5.0)
            current_frame_idx = int(target_sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            playback_start_time = time.perf_counter() - target_sec
            print(f"Rewind to {format_time(target_sec)}")

        elif key in (ord("d"), ord("D"), 83, 2555904):  # Fast forward 5s
            target_sec = min(duration, (current_frame_idx / fps) + 5.0)
            current_frame_idx = int(target_sec * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
            playback_start_time = time.perf_counter() - target_sec
            print(f"Jump forward to {format_time(target_sec)}")

        elif key in (ord("o"), ord("O")):  # Open with external system player
            print("\nOpening video in your system default media player...")
            try:
                os.startfile(os.path.abspath(video_path))
            except Exception as e:
                print(f"Could not open external player: {e}")

    cap.release()
    cv2.destroyAllWindows()
    print("Playback finished.")


def play_live_realtime(video_path, settings):
    """
    Real-time frame-by-frame AI conversion preview.
    (Note: Runs at ~1-3 FPS on CPU due to neural network inference per frame).
    """
    print("\n" + "!" * 60)
    print("  NOTICE: Live real-time AI depth conversion on CPU runs at")
    print("  approximately 1-3 FPS. For smooth 30 FPS playback without")
    print("  delay, use option [1] to convert the video to 3D MP4 first.")
    print("!" * 60 + "\n")

    strength = settings["3d_strength"]
    maximum_disparity = settings["maximum_disparity"]
    invert_depth = settings["depth_inversion"]
    smoothing = settings["temporal_smoothing"]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    print("Loading AI depth estimator...")
    depth_estimator = DepthEstimator()
    smoother = TemporalSmoother(alpha=smoothing)

    window_name = "2D to 3D Live AI Preview (CPU Mode)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print("\nControls: SPACE = Pause/Resume | Q = Quit\n")
    paused = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("End of video.")
                break

            # Resize preview frame for faster CPU processing
            frame_resized = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)

            # AI Depth
            t0 = time.perf_counter()
            depth = depth_estimator.estimate(frame_resized)
            depth = smoother.apply(depth)

            # Disparity and Stereo
            disparity = depth_to_disparity(
                depth,
                maximum_disparity=maximum_disparity,
                strength=strength,
                invert=invert_depth
            )
            left, right = create_stereo_pair(frame_resized, disparity)
            anaglyph = create_anaglyph(left, right)
            proc_time = time.perf_counter() - t0
            current_fps = 1.0 / max(0.001, proc_time)

            # Status overlay
            cv2.putText(
                anaglyph,
                f"Live AI Speed: {current_fps:.1f} FPS (Convert to MP4 for 30 FPS smooth)",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

            cv2.imshow(window_name, anaglyph)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


def main():
    print("=" * 55)
    print("       2D TO 3D ANAGLYPH VIDEO PLAYER")
    print("=" * 55)

    settings_path = os.path.join(PROJECT_ROOT, "settings.json")
    settings = load_settings(settings_path)

    print("\nLoaded Calibration Settings:")
    print(f"  3D Strength       : {settings.get('3d_strength', 1.0)}")
    print(f"  Maximum Disparity : {settings.get('maximum_disparity', 15)}")
    print(f"  Depth Inversion   : {settings.get('depth_inversion', False)}")
    print(f"  Temporal Smoothing: {settings.get('temporal_smoothing', 0.7)}")

    # Allow passing video via command-line argument or file dialog
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        video_path = sys.argv[1]
    else:
        video_path = select_video()

    if not video_path:
        # Default sample fallback
        sample_path = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")
        if os.path.exists(sample_path):
            print(f"\nNo video selected. Using sample video: {sample_path}")
            video_path = sample_path
        else:
            print("No video selected.")
            return

    video_path = os.path.abspath(video_path)
    base_name = os.path.basename(video_path)
    print(f"\nSelected Video: {base_name}")

    # Check if already a converted 3D video
    is_already_3d = "_3d." in base_name.lower() or "anaglyph" in base_name.lower()

    if is_already_3d:
        print("Detected pre-converted 3D video. Starting smooth playback at native FPS...")
        play_converted_video(video_path)
        return

    # Check if a pre-converted 3D version already exists on disk
    base, ext = os.path.splitext(video_path)
    converted_path = f"{base}_3d{ext}"

    if os.path.exists(converted_path):
        print(f"\nFound existing converted 3D video: {os.path.basename(converted_path)}")
        choice = input("Do you want to play the converted 3D video smoothly without delay? [Y/n]: ").strip().lower()
        if choice in ("", "y", "yes"):
            play_converted_video(converted_path)
            return

    # User options for 2D video
    print("\n" + "-" * 55)
    print("HOW WOULD YOU LIKE TO PLAY THIS VIDEO?")
    print("-" * 55)
    print("[1] Online Real-Time 3D (INSTANT, 30 FPS, ZERO DELAY)")
    print("    -> Converts and plays in 3D on-the-fly immediately. No waiting!")
    print("[2] Convert to 3D MP4 first (Deep AI Model + Audio)")
    print("    -> Pre-renders full AI depth with original sound to a permanent MP4.")
    print("[3] Live AI Model Preview (Slow ~1-2 FPS on CPU)")
    print("-" * 55)

    choice = input("Enter choice [1, 2, or 3] (Default: 1): ").strip()

    if choice in ("1", "", "online", "realtime"):
        play_online_realtime_3d(video_path, settings)
    elif choice in ("3", "live"):
        play_live_realtime(video_path, settings)
    else:
        # Run conversion first
        out_3d_file = convert_2d_to_3d_video(
            input_path=video_path,
            output_path=converted_path,
            settings=settings,
            batch_size=4
        )
        print("\nStarting smooth 3D playback without delay...")
        play_converted_video(out_3d_file)


if __name__ == "__main__":
    main()
