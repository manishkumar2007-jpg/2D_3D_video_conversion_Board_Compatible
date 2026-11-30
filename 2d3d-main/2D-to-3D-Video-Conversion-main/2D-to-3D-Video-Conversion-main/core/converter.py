import os
import sys
import time
import subprocess
import cv2
import numpy as np
from tqdm import tqdm

from core.depth_estimator import DepthEstimator
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings


def get_ffmpeg_binary():
    """Find a usable ffmpeg executable, trying imageio-ffmpeg first, then PATH."""
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if os.path.exists(ffmpeg_exe):
            return ffmpeg_exe
    except Exception:
        pass

    import shutil
    ffmpeg_on_path = shutil.which("ffmpeg")
    return ffmpeg_on_path


def check_audio_stream(ffmpeg_exe, video_path):
    """Check if the video has an audio stream."""
    if not ffmpeg_exe or not os.path.exists(video_path):
        return False
    try:
        cmd = [ffmpeg_exe, "-i", video_path]
        result = subprocess.run(cmd, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True, errors="replace")
        return "Audio:" in result.stderr
    except Exception:
        return False


def convert_2d_to_3d_video(
    input_path,
    output_path=None,
    settings=None,
    batch_size=4,
    target_size=None,
    max_frames=None,
    progress_callback=None
):
    """
    Convert a 2D video file into a standalone 3D Red/Cyan Anaglyph video (.mp4).
    Preserves frame rate, resolution, and audio track.

    Args:
        input_path (str): Path to input 2D video.
        output_path (str, optional): Path to output 3D video. Defaults to <name>_3d.mp4.
        settings (dict, optional): Custom settings dict. If None, loads from settings.json.
        batch_size (int): Number of frames to process in each AI depth batch.
        target_size (tuple, optional): (width, height) to resize output, or None for original.
        progress_callback (callable, optional): callback(current_frame, total_frames, speed_fps).

    Returns:
        str: Absolute path to the converted 3D video.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_3d.mp4"

    if settings is None:
        settings = load_settings()

    strength = float(settings.get("3d_strength", 1.0))
    maximum_disparity = int(settings.get("maximum_disparity", 15))
    invert_depth = bool(settings.get("depth_inversion", False))
    smoothing = float(settings.get("temporal_smoothing", 0.7))

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_target = min(total_frames, max_frames) if (max_frames and max_frames > 0) else total_frames

    out_width = target_size[0] if target_size else orig_width
    out_height = target_size[1] if target_size else orig_height

    print("\n" + "=" * 55)
    print("           2D TO 3D VIDEO CONVERTER")
    print("=" * 55)
    print(f"Input File       : {input_path}")
    print(f"Output File      : {output_path}")
    print(f"Resolution       : {out_width} x {out_height} (Original: {orig_width} x {orig_height})")
    print(f"Framerate (FPS)  : {fps:.2f}")
    print(f"Total Frames     : {frames_target} of {total_frames}")
    print(f"Batch Size       : {batch_size}")
    print(f"Disparity / Str  : max {maximum_disparity} px / strength {strength:.2f}")
    print(f"Temporal Smooth  : alpha {smoothing:.2f}")
    print("=" * 55)

    # Initialize AI Depth Estimator and Temporal Smoother
    depth_estimator = DepthEstimator()
    smoother = TemporalSmoother(alpha=smoothing)

    # Temporary video file for intermediate OpenCV frames
    ffmpeg_exe = get_ffmpeg_binary()
    has_audio = check_audio_stream(ffmpeg_exe, input_path)

    temp_video_path = output_path
    if has_audio:
        base, ext = os.path.splitext(output_path)
        temp_video_path = f"{base}_temp_noaudio{ext}"

    # Setup VideoWriter (try mp4v, fallback to XVID)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (out_width, out_height))

    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(temp_video_path, fourcc, fps, (out_width, out_height))

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not initialize video writer for: {temp_video_path}")

    start_time = time.time()
    frames_processed = 0

    pbar = tqdm(total=frames_target, desc="Converting to 3D", unit="frame")

    try:
        while frames_processed < frames_target:
            # Read a batch of frames
            batch = []
            needed = min(batch_size, frames_target - frames_processed)
            for _ in range(needed):
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if (out_width, out_height) != (frame.shape[1], frame.shape[0]):
                    frame = cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
                batch.append(frame)

            if not batch:
                break

            # AI Depth Estimation (batched)
            depth_maps = depth_estimator.estimate_batch(batch)

            for frame, raw_depth in zip(batch, depth_maps):
                # Temporal smoothing
                depth = smoother.apply(raw_depth)

                # Depth to disparity
                disparity = depth_to_disparity(
                    depth,
                    maximum_disparity=maximum_disparity,
                    strength=strength,
                    invert=invert_depth
                )

                # Stereo views
                left, right = create_stereo_pair(frame, disparity)

                # Anaglyph Red/Cyan
                anaglyph = create_anaglyph(left, right)

                # Write frame
                writer.write(anaglyph)

            frames_processed += len(batch)
            pbar.update(len(batch))

            if progress_callback:
                elapsed = time.time() - start_time
                current_fps = frames_processed / max(0.001, elapsed)
                progress_callback(frames_processed, total_frames, current_fps)

    finally:
        pbar.close()
        cap.release()
        writer.release()

    elapsed_total = time.time() - start_time
    avg_fps = frames_processed / max(0.001, elapsed_total)
    print(f"\nVideo rendering completed: {frames_processed} frames in {elapsed_total:.1f}s ({avg_fps:.2f} FPS)")

    # Audio remuxing if original had audio and ffmpeg is present
    if has_audio and ffmpeg_exe:
        print("\nMuxing original audio track into 3D video...")
        try:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i", temp_video_path,
                "-i", input_path,
                "-c:v", "copy",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                output_path
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(temp_video_path) and temp_video_path != output_path:
                os.remove(temp_video_path)
            print("Audio track successfully merged!")
        except Exception as e:
            print(f"Warning: Audio remux failed ({e}). Keeping video without audio.")
            if os.path.exists(temp_video_path) and temp_video_path != output_path:
                if os.path.exists(output_path):
                    os.remove(output_path)
                os.rename(temp_video_path, output_path)

    print("\n" + "=" * 55)
    print("           CONVERSION COMPLETE!")
    print(f"Saved 3D Video: {output_path}")
    print("=" * 55 + "\n")

    return os.path.abspath(output_path)
