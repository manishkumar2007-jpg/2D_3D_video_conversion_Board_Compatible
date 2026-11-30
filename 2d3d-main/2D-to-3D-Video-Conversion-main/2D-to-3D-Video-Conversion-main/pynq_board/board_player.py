#!/usr/bin/env python3
"""
PYNQ-Z2 three-option video player.

Option 1: Real-time 3D video with synchronized audio.
Option 2: Neuromorphic/bio-inspired 3D video with audio.
Option 3: Live depth-map preview with audio.

Video processing runs on the Zynq ARM CPU.
HDMI and audio use the standard PYNQ-Z2 Base Overlay.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave

import cv2
import numpy as np

from pynq.overlays.base import BaseOverlay
from pynq.lib.video import VideoMode


# ---------------------------------------------------------
# PROJECT PATH
# ---------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ---------------------------------------------------------
# PROJECT MODULES
# ---------------------------------------------------------

from core.realtime_depth import RealTimeDepthEngine
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings

from neuro.neuromorphic_depth import NeuromorphicDepthEngine


# ---------------------------------------------------------
# AUDIO EXTRACTION
# ---------------------------------------------------------

def extract_audio_to_wav(video_path, wav_path):
    """
    Extract stereo 48 kHz, 24-bit PCM audio.
    """

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        raise RuntimeError(
            "FFmpeg was not found. Install it on the PYNQ board:\n"
            "sudo apt update && sudo apt install -y ffmpeg"
        )

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-i", video_path,
        "-vn",
        "-map", "0:a:0",
        "-ac", "2",
        "-ar", "48000",
        "-c:a", "pcm_s24le",
        wav_path,
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0 or not os.path.isfile(wav_path):
        message = result.stderr.strip() or "No audio stream could be extracted."
        raise RuntimeError("Audio extraction failed:\n" + message)

    with wave.open(wav_path, "rb") as wav:

        if wav.getnchannels() != 2 or wav.getframerate() != 48000:
            raise RuntimeError(
                "Extracted WAV is not stereo 48 kHz."
            )

        return wav.getnframes() / float(wav.getframerate())


# ---------------------------------------------------------
# HDMI OUTPUT
# ---------------------------------------------------------

def make_output_frame(hdmi_out, image):
    """
    Fit a BGR image into the HDMI framebuffer.
    """

    canvas = hdmi_out.newframe()
    canvas[:] = 0

    frame_h, frame_w = canvas.shape[:2]
    image_h, image_w = image.shape[:2]

    scale = min(
        frame_w / float(image_w),
        frame_h / float(image_h)
    )

    draw_w = max(1, int(image_w * scale))
    draw_h = max(1, int(image_h * scale))

    fitted = cv2.resize(
        image,
        (draw_w, draw_h),
        interpolation=cv2.INTER_LINEAR
    )

    x0 = (frame_w - draw_w) // 2
    y0 = (frame_h - draw_h) // 2

    canvas[
        y0:y0 + draw_h,
        x0:x0 + draw_w,
        :3
    ] = fitted

    return canvas


# ---------------------------------------------------------
# OPTION FRAME PROCESSING
# ---------------------------------------------------------

def build_option_frame(
    option,
    frame,
    engines,
    smoother,
    settings,
    elapsed
):
    """
    Process a frame according to the selected option.
    """

    proc_width = engines["width"]
    proc_height = engines["height"]

    small = cv2.resize(
        frame,
        (proc_width, proc_height),
        interpolation=cv2.INTER_AREA
    )

    # -----------------------------------------------------
    # OPTION 1: REAL-TIME 3D VIDEO
    # -----------------------------------------------------

    if option == 1:

        depth = engines["realtime"].estimate(small)

        depth = smoother.apply(depth)

        disparity = depth_to_disparity(
            depth,
            maximum_disparity=int(
                settings.get("maximum_disparity", 15)
            ),
            strength=float(
                settings.get("3d_strength", 1.0)
            ),
            invert=bool(
                settings.get("depth_inversion", False)
            ),
        )

        left, right = create_stereo_pair(
            small,
            disparity
        )

        output = create_anaglyph(left, right)

        label = "OPTION 1 - REAL-TIME 3D"

    # -----------------------------------------------------
    # OPTION 2: NEUROMORPHIC 3D VIDEO
    # -----------------------------------------------------

    elif option == 2:

        result = engines["neuromorphic"].process_frame(
            small,
            elapsed
        )

        depth = result["depth"]

        disparity = depth_to_disparity(
            depth,
            maximum_disparity=int(
                settings.get("maximum_disparity", 15)
            ),
            strength=float(
                settings.get("3d_strength", 1.0)
            ),
            invert=bool(
                settings.get("depth_inversion", False)
            ),
        )

        left, right = create_stereo_pair(
            small,
            disparity
        )

        output = create_anaglyph(left, right)

        label = "OPTION 2 - NEUROMORPHIC 3D"

    # -----------------------------------------------------
    # OPTION 3: LIVE DEPTH PREVIEW
    # -----------------------------------------------------

    elif option == 3:

        depth = engines["realtime"].estimate(small)

        depth_u8 = np.clip(
            depth * 255.0,
            0,
            255
        ).astype(np.uint8)

        depth_view = cv2.applyColorMap(
            depth_u8,
            cv2.COLORMAP_JET
        )

        output = np.hstack(
            (small, depth_view)
        )

        label = "OPTION 3 - LIVE DEPTH PREVIEW"

    else:

        raise ValueError(
            "Option must be 1, 2, or 3."
        )

    # -----------------------------------------------------
    # DISPLAY LABEL
    # -----------------------------------------------------

    cv2.putText(
        output,
        "{}  {:05.1f}s".format(label, elapsed),
        (5, max(18, output.shape[0] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 255, 255),
        1,
        cv2.LINE_AA
    )

    return output


# ---------------------------------------------------------
# MAIN PYNQ PLAYER
# ---------------------------------------------------------

def play_pynq_option(
    video_path,
    option=1,
    max_processing_width=320
):

    video_path = os.path.abspath(video_path)

    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            "Video file not found: " + video_path
        )

    if option not in (1, 2, 3):
        raise ValueError(
            "Choose option 1, 2, or 3."
        )

    # -----------------------------------------------------
    # LOAD SETTINGS
    # -----------------------------------------------------

    settings = load_settings(
        os.path.join(PROJECT_ROOT, "settings.json")
    )

    # -----------------------------------------------------
    # OPEN VIDEO
    # -----------------------------------------------------

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(
            "OpenCV could not open video: " + video_path
        )

    fps = float(
        cap.get(cv2.CAP_PROP_FPS)
    )

    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    source_width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    source_height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    frame_count = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if source_width <= 0 or source_height <= 0:
        cap.release()

        raise RuntimeError(
            "Could not read video dimensions."
        )

    video_duration = (
        frame_count / fps
        if frame_count > 0
        else 0.0
    )

    # -----------------------------------------------------
    # PROCESSING RESOLUTION
    # -----------------------------------------------------

    proc_width = min(
        max_processing_width,
        source_width
    )

    proc_height = max(
        1,
        int(
            source_height * proc_width / source_width
        )
    )

    # -----------------------------------------------------
    # INITIALIZE PROCESSING ENGINES
    # -----------------------------------------------------

    engines = {

        "width": proc_width,

        "height": proc_height,

        "realtime": RealTimeDepthEngine(
            height=proc_height,
            width=proc_width
        ),

        "neuromorphic": NeuromorphicDepthEngine(
            height=proc_height,
            width=proc_width
        ),
    }

    smoother = TemporalSmoother(
        alpha=float(
            settings.get("temporal_smoothing", 0.7)
        )
    )

    # -----------------------------------------------------
    # TEMPORARY AUDIO FILE
    # -----------------------------------------------------

    temp_dir = tempfile.mkdtemp(
        prefix="pynq_3d_audio_"
    )

    wav_path = os.path.join(
        temp_dir,
        "source_audio.wav"
    )

    hdmi_out = None
    board_audio = None
    audio_thread = None

    try:

        # -------------------------------------------------
        # EXTRACT AUDIO
        # -------------------------------------------------

        print("Extracting audio...")

        audio_duration = extract_audio_to_wav(
            video_path,
            wav_path
        )

        # -------------------------------------------------
        # LOAD PYNQ OVERLAY
        # -------------------------------------------------

        print("Loading PYNQ-Z2 Base Overlay...")

        base = BaseOverlay("base.bit")

        board_audio = base.audio

        print("Loading audio into ADAU1761 codec...")

        board_audio.load(wav_path)

        # -------------------------------------------------
        # HDMI CONFIGURATION
        # -------------------------------------------------

        hdmi_out = base.video.hdmi_out

        hdmi_out.configure(
            VideoMode(640, 480, 24, 60)
        )

        hdmi_out.start()

        # -------------------------------------------------
        # AUDIO THREAD
        # -------------------------------------------------

        audio_started = threading.Event()
        audio_finished = threading.Event()

        audio_errors = []

        def audio_worker():

            try:

                audio_started.set()

                board_audio.play()

            except Exception as exc:

                audio_errors.append(exc)

            finally:

                audio_finished.set()

        audio_thread = threading.Thread(
            target=audio_worker,
            name="pynq-audio-playback",
            daemon=True
        )

        # -------------------------------------------------
        # PLAYBACK INFORMATION
        # -------------------------------------------------

        names = {

            1: "Real-time 3D video with synchronized audio",

            2: "Neuromorphic 3D video with synchronized audio",

            3: "Live depth-map preview with synchronized audio",
        }

        print("\n{}".format(names[option]))

        print(
            "Processing size: {} x {}".format(
                proc_width,
                proc_height
            )
        )

        print(
            "Source FPS: {:.2f}".format(fps)
        )

        print(
            "HDMI: 640 x 480 | Audio: board headphone output"
        )

        print(
            "Press Ctrl+C in the terminal to stop.\n"
        )

        # -------------------------------------------------
        # START AUDIO
        # -------------------------------------------------

        audio_thread.start()

        if not audio_started.wait(timeout=5):

            raise RuntimeError(
                "Audio playback thread did not start."
            )

        # -------------------------------------------------
        # VIDEO PLAYBACK CLOCK
        # -------------------------------------------------

        playback_start = time.monotonic()

        current_frame = -1

        playback_duration = (
            min(video_duration, audio_duration)
            if video_duration > 0
            else audio_duration
        )

        # -------------------------------------------------
        # MAIN VIDEO LOOP
        # -------------------------------------------------

        while True:

            if audio_errors:

                raise RuntimeError(
                    "PYNQ audio playback failed: {}".format(
                        audio_errors[0]
                    )
                )

            elapsed = (
                time.monotonic() - playback_start
            )

            if (
                elapsed >= playback_duration
                or audio_finished.is_set()
            ):
                break

            target_frame = max(
                0,
                int(elapsed * fps)
            )

            if frame_count > 0:

                target_frame = min(
                    target_frame,
                    frame_count - 1
                )

            if target_frame <= current_frame:

                time.sleep(0.002)

                continue

            if target_frame > current_frame + 1:

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    target_frame
                )

            ok, frame = cap.read()

            if not ok or frame is None:
                break

            current_frame = target_frame

            # ---------------------------------------------
            # PROCESS SELECTED OPTION
            # ---------------------------------------------

            output = build_option_frame(
                option,
                frame,
                engines,
                smoother,
                settings,
                elapsed
            )

            # ---------------------------------------------
            # SEND FRAME TO HDMI
            # ---------------------------------------------

            hdmi_out.writeframe(
                make_output_frame(
                    hdmi_out,
                    output
                )
            )

        print("Playback finished.")

    # -----------------------------------------------------
    # CLEANUP
    # -----------------------------------------------------

    finally:

        cap.release()

        if hdmi_out is not None:

            try:
                hdmi_out.stop()
            except Exception:
                pass

        if (
            board_audio is not None
            and hasattr(board_audio, "stop")
        ):

            try:
                board_audio.stop()
            except Exception:
                pass

        shutil.rmtree(
            temp_dir,
            ignore_errors=True
        )


# ---------------------------------------------------------
# BACKWARD COMPATIBILITY
# ---------------------------------------------------------

def play_pynq_option1(
    video_path,
    max_processing_width=320
):

    return play_pynq_option(
        video_path,
        option=1,
        max_processing_width=max_processing_width
    )


# ---------------------------------------------------------
# PROGRAM ENTRY POINT
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="PYNQ-Z2 three-option 3D video and audio player"
    )

    parser.add_argument(
        "video",
        nargs="?",
        default=os.path.join(
            PROJECT_ROOT,
            "video",
            "sample.mp4"
        ),
        help="Video file containing an audio track"
    )

    parser.add_argument(
        "--option",
        type=int,
        choices=(1, 2, 3),
        help="Run one option directly; omit it to show the option menu"
    )

    parser.add_argument(
        "--max-width",
        type=int,
        default=320,
        help="Maximum CPU processing width (default: 320; use 240 or 160 if slow)"
    )

    args = parser.parse_args()

    if args.max_width < 160:

        parser.error(
            "--max-width must be at least 160"
        )

    option = args.option

    # -----------------------------------------------------
    # OPTION MENU
    # -----------------------------------------------------

    if option is None:

        print(
            "\n========== PYNQ-Z2 3D VIDEO PLAYER =========="
        )

        print(
            "1. Real-time 3D video + synchronized audio"
        )

        print(
            "2. Neuromorphic 3D video + synchronized audio"
        )

        print(
            "3. Live depth-map preview + synchronized audio"
        )

        print(
            "============================================="
        )

        try:

            option = int(
                input("Select option (1/2/3): ").strip()
            )

        except (ValueError, EOFError):

            parser.error(
                "Please enter 1, 2, or 3."
            )

        if option not in (1, 2, 3):

            parser.error(
                "Please select 1, 2, or 3."
            )

    # -----------------------------------------------------
    # RUN PLAYER
    # -----------------------------------------------------

    try:

        play_pynq_option(
            args.video,
            option,
            args.max_width
        )

    except KeyboardInterrupt:

        print("\nStop requested.")

    except Exception as exc:

        print("\nERROR:", exc)

        raise


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------

if __name__ == "__main__":

    main()