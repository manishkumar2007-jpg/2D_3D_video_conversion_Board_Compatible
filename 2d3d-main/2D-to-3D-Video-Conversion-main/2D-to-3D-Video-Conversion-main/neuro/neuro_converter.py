import os
import sys
import time
import subprocess
import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from neuro.neuromorphic_depth import NeuromorphicDepthEngine
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings
from core.converter import get_ffmpeg_binary, check_audio_stream


def convert_video_neuromorphic(
    input_path,
    output_path=None,
    settings=None,
    dvs_threshold=0.15,
    target_size=None
):
    """
    Convert a 2D video to a 3D Anaglyph MP4 using the Neuromorphic Engine.
    Runs at 60-100+ FPS on CPU (ultra-fast, energy-efficient conversion).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input video not found: {input_path}")

    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_neuro_3d.mp4"

    if settings is None:
        settings = load_settings()

    strength = float(settings.get("3d_strength", 1.0))
    max_disp = int(settings.get("maximum_disparity", 15))
    invert = bool(settings.get("depth_inversion", False))
    smoothing = float(settings.get("temporal_smoothing", 0.7))

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_w = target_size[0] if target_size else orig_w
    out_h = target_size[1] if target_size else orig_h

    print("\n" + "=" * 60)
    print("      NEUROMORPHIC 2D TO 3D VIDEO CONVERTER")
    print("=" * 60)
    print(f"Input File      : {input_path}")
    print(f"Output File     : {output_path}")
    print(f"Resolution      : {out_w} x {out_h}")
    print(f"FPS             : {fps:.2f}")
    print(f"Total Frames    : {total_frames}")
    print(f"DVS Threshold   : {dvs_threshold}")
    print("=" * 60 + "\n")

    engine = NeuromorphicDepthEngine(height=out_h, width=out_w, dvs_threshold=dvs_threshold)
    smoother = TemporalSmoother(alpha=smoothing)

    ffmpeg_exe = get_ffmpeg_binary()
    has_audio = check_audio_stream(ffmpeg_exe, input_path)

    temp_video = output_path
    if has_audio:
        base, ext = os.path.splitext(output_path)
        temp_video = f"{base}_temp_noaudio{ext}"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_video, fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(temp_video, fourcc, fps, (out_w, out_h))

    start_time = time.time()
    frames_done = 0
    total_spikes = 0

    pbar = tqdm(total=total_frames, desc="Neuromorphic 3D Conversion", unit="frame")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            if (out_w, out_h) != (frame.shape[1], frame.shape[0]):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

            cur_sec = frames_done / fps
            data = engine.process_frame(frame, timestamp_sec=cur_sec)
            total_spikes += data["event_count"]

            depth = smoother.apply(data["depth"])
            disp = depth_to_disparity(depth, maximum_disparity=max_disp, strength=strength, invert=invert)
            left, right = create_stereo_pair(frame, disp)
            anaglyph = create_anaglyph(left, right)

            writer.write(anaglyph)
            frames_done += 1
            pbar.update(1)

    finally:
        pbar.close()
        cap.release()
        writer.release()

    elapsed = time.time() - start_time
    avg_fps = frames_done / max(0.001, elapsed)
    print(f"\nRendered {frames_done} frames in {elapsed:.1f}s ({avg_fps:.1f} FPS!)")
    print(f"Total DVS Retinal Spikes Processed: {total_spikes:,}")

    if has_audio and ffmpeg_exe:
        print("\nMuxing original audio track...")
        try:
            cmd = [
                ffmpeg_exe, "-y",
                "-i", temp_video,
                "-i", input_path,
                "-c:v", "copy",
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0?",
                "-shortest",
                output_path
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(temp_video) and temp_video != output_path:
                os.remove(temp_video)
            print("Audio track merged successfully!")
        except Exception as e:
            print(f"Audio mux error: {e}")
            if os.path.exists(temp_video) and temp_video != output_path:
                if os.path.exists(output_path):
                    os.remove(output_path)
                os.rename(temp_video, output_path)

    print("\n" + "=" * 60)
    print(f"SUCCESS! Neuromorphic 3D Video saved to:\n{output_path}")
    print("=" * 60 + "\n")
    return os.path.abspath(output_path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Neuromorphic 2D to 3D Video Converter")
    parser.add_argument("--input", "-i", type=str, default=None, help="Input 2D video")
    parser.add_argument("--output", "-o", type=str, default=None, help="Output 3D video")
    args = parser.parse_args()

    input_file = args.input
    if not input_file:
        sample = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")
        if os.path.exists(sample):
            input_file = sample
        else:
            print("Please specify --input <video_path>")
            sys.exit(1)

    convert_video_neuromorphic(input_file, args.output)

