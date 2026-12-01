import os
import sys
import time

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

from PySide6.QtWidgets import QApplication, QFileDialog

from audio.audio_player import AudioPlayer

from core.realtime_depth import RealTimeDepthEngine
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings

from neuro.neuromorphic_depth import NeuromorphicDepthEngine


VIDEO_EXTENSIONS = "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"


# --------------------------------------------------
# CREATE APPLICATION
# --------------------------------------------------

def create_app():
    app = QApplication.instance()

    if app is None:
        app = QApplication(sys.argv)

    return app


# --------------------------------------------------
# SELECT VIDEO
# --------------------------------------------------

def select_video(app):

    video_folder = os.path.join(PROJECT_ROOT, "videos")

    if not os.path.isdir(video_folder):
        video_folder = PROJECT_ROOT

    video_path, _ = QFileDialog.getOpenFileName(
        None,
        "Select Video",
        video_folder,
        f"Video Files ({VIDEO_EXTENSIONS})"
    )

    app.processEvents()

    return video_path


# --------------------------------------------------
# MAIN MENU
# --------------------------------------------------

def show_menu():

    print("\n==============================================")
    print("       2D TO 3D VIDEO CONVERSION PLAYER")
    print("==============================================")

    print("1. Real-Time 3D Video + Synchronized Audio")
    print("2. Neuromorphic 3D Processing + Audio")
    print("3. Live Depth Model Preview + Audio")
    print("0. Exit")

    print("==============================================")

    while True:

        choice = input("Select option: ").strip()

        if choice in ["0", "1", "2", "3"]:
            return int(choice)

        print("Invalid option. Try again.")


# --------------------------------------------------
# FORMAT TIME
# --------------------------------------------------

def format_time(seconds):

    seconds = max(0, float(seconds))

    minutes = int(seconds // 60)

    seconds = int(seconds % 60)

    return f"{minutes:02d}:{seconds:02d}"


# --------------------------------------------------
# INITIALIZE PROCESSORS
# --------------------------------------------------

def initialize_processors(option, height, width, settings):

    processors = {}

    if option == 1:

        processors["depth"] = RealTimeDepthEngine(
            height,
            width
        )

        processors["neuro"] = None

    else:

        processors["depth"] = None

        processors["neuro"] = NeuromorphicDepthEngine(
            height,
            width
        )

    processors["smoother"] = TemporalSmoother(
        alpha=float(settings.get("temporal_smoothing", 0.7))
    )

    return processors


# --------------------------------------------------
# PROCESS VIDEO FRAME
# --------------------------------------------------

def process_frame(
    option,
    frame,
    processors,
    settings,
    timestamp
):

    # OPTION 1
    # REAL-TIME 3D CONVERSION

    if option == 1:

        depth = processors["depth"].estimate(frame)

        depth = processors["smoother"].apply(depth)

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
            )
        )

        left, right = create_stereo_pair(
            frame,
            disparity
        )

        output = create_anaglyph(
            left,
            right
        )

        title = "OPTION 1 - REAL TIME 3D"


    # OPTION 2
    # NEUROMORPHIC 3D PROCESSING

    elif option == 2:

        result = processors["neuro"].process_frame(
            frame,
            timestamp_sec=timestamp
        )

        depth = result["depth"]

        depth = processors["smoother"].apply(depth)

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
            )
        )

        left, right = create_stereo_pair(
            frame,
            disparity
        )

        output = create_anaglyph(
            left,
            right
        )

        title = "OPTION 2 - NEUROMORPHIC 3D"


    # OPTION 3
    # LIVE DEPTH PREVIEW

    elif option == 3:

        result = processors["neuro"].process_frame(
            frame,
            timestamp_sec=timestamp
        )

        depth = result["depth"]

        depth = processors["smoother"].apply(depth)

        depth_image = np.clip(
            depth * 255,
            0,
            255
        ).astype(np.uint8)

        depth_coloured = cv2.applyColorMap(
            depth_image,
            cv2.COLORMAP_TURBO
        )

        output = np.hstack((
            frame,
            depth_coloured
        ))

        title = "OPTION 3 - LIVE DEPTH PREVIEW"


    # STATUS BAR

    cv2.rectangle(
        output,
        (0, output.shape[0] - 30),
        (output.shape[1], output.shape[0]),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        output,
        title,
        (10, output.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1
    )

    return output


# --------------------------------------------------
# PLAY VIDEO WITH AUDIO
# --------------------------------------------------

def play_video_with_audio(video_path, option, settings, app):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print("ERROR: Cannot open video.")

        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = total_frames / fps

    # Resize for smoother processing

    processing_width = min(width, 640)

    processing_height = int(
        height * processing_width / width
    )

    # INITIALIZE AUDIO (if the selected video contains an audio stream).
    # Videos without audio continue using a simple monotonic playback clock.

    audio = None
    audio_enabled = False

    try:
        audio = AudioPlayer(video_path, app)

        print("\nLoading media...")

        audio_enabled = audio.wait_until_ready()

        if audio_enabled:
            print("Audio track detected. Audio will follow the video.")

        else:
            print("No audio track detected. Playing video silently.")

            audio.stop()
            audio = None

    except Exception as error:

        # A media/audio backend issue should not prevent silent video playback.

        print("Audio unavailable; continuing without audio:", error)

        if audio is not None:
            try:
                audio.stop()
            except Exception:
                pass

        audio = None
        audio_enabled = False


    # INITIALIZE PROCESSORS

    processors = initialize_processors(
        option,
        processing_height,
        processing_width,
        settings
    )

    window_name = f"Option {option} - Video Player"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL
    )

    print("\n==============================================")
    print("VIDEO PLAYBACK STARTED")
    print("==============================================")

    print("SPACE : Pause / Resume")
    print("R     : Restart")
    print("A     : Rewind 5 seconds")
    print("D     : Forward 5 seconds")
    print("Q     : Exit")

    print("==============================================")

    current_frame = -1

    paused = False

    silent_position = 0.0

    silent_clock_started = time.perf_counter()

    if audio_enabled:
        audio.play()

    try:

        while True:

            app.processEvents()

            if not paused:

                # Use the audio timeline when available; otherwise use a
                # monotonic clock so silent videos retain normal playback.

                if audio_enabled:

                    audio_position = audio.position_seconds()

                    if audio.is_finished():

                        print("\\nPlayback finished.")

                        break

                else:

                    audio_position = silent_position + (
                        time.perf_counter() - silent_clock_started
                    )

                    if (
                        duration > 0
                        and audio_position >= duration
                        and current_frame >= total_frames - 1
                    ):

                        print("\\nPlayback finished.")

                        break


                target_frame = int(
                    audio_position * fps
                )

                if total_frames > 0:

                    target_frame = min(
                        target_frame,
                        total_frames - 1
                    )

                if target_frame > current_frame:

                    if target_frame > current_frame + 1:

                        cap.set(
                            cv2.CAP_PROP_POS_FRAMES,
                            target_frame
                        )

                    ret, frame = cap.read()

                    if not ret:
                        break

                    current_frame = target_frame

                    frame = cv2.resize(
                        frame,
                        (
                            processing_width,
                            processing_height
                        )
                    )

                    timestamp = current_frame / fps

                    output = process_frame(
                        option,
                        frame,
                        processors,
                        settings,
                        timestamp
                    )

                    time_text = (
                        f"{format_time(audio_position)} / "
                        f"{format_time(duration)}"
                    )

                    cv2.putText(
                        output,
                        time_text,
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        1
                    )

                    cv2.imshow(
                        window_name,
                        output
                    )


            # KEYBOARD CONTROLS

            key = cv2.waitKey(5) & 0xFF


            # EXIT

            if key in [ord("q"), ord("Q"), 27]:

                break


            # PAUSE / RESUME

            elif key == ord(" "):

                paused = not paused

                if paused:

                    if audio_enabled:

                        audio.pause()

                    else:

                        silent_position += (
                            time.perf_counter() - silent_clock_started
                        )

                    print("Paused.")

                else:

                    if audio_enabled:

                        audio.play()

                    else:

                        silent_clock_started = time.perf_counter()

                    print("Resumed.")


            # RESTART

            elif key in [ord("r"), ord("R")]:

                if audio_enabled:

                    audio.seek_seconds(0)

                else:

                    silent_position = 0.0

                    silent_clock_started = time.perf_counter()

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )

                current_frame = -1

                processors = initialize_processors(
                    option,
                    processing_height,
                    processing_width,
                    settings
                )

                paused = False

                if audio_enabled:

                    audio.play()

                print("Restarted.")


            # REWIND

            elif key in [ord("a"), ord("A"), 81]:

                current_position = (
                    audio.position_seconds() if audio_enabled
                    else silent_position + (
                        0 if paused
                        else time.perf_counter() - silent_clock_started
                    )
                )

                target = max(0, current_position - 5)

                if audio_enabled:

                    audio.seek_seconds(target)

                else:

                    silent_position = target

                    silent_clock_started = time.perf_counter()

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    int(target * fps)
                )

                current_frame = int(target * fps) - 1

                processors = initialize_processors(
                    option,
                    processing_height,
                    processing_width,
                    settings
                )

                print("Rewind:", format_time(target))


            # FORWARD

            elif key in [ord("d"), ord("D"), 83]:

                current_position = (
                    audio.position_seconds() if audio_enabled
                    else silent_position + (
                        0 if paused
                        else time.perf_counter() - silent_clock_started
                    )
                )

                target = min(duration, current_position + 5)

                if audio_enabled:

                    audio.seek_seconds(target)

                else:

                    silent_position = target

                    silent_clock_started = time.perf_counter()

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    int(target * fps)
                )

                current_frame = int(target * fps) - 1

                processors = initialize_processors(
                    option,
                    processing_height,
                    processing_width,
                    settings
                )

                print("Forward:", format_time(target))


    finally:

        if audio_enabled and audio is not None:

            audio.stop()

        cap.release()

        cv2.destroyAllWindows()

        print("\nPlayer closed.")


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    app = create_app()

    settings_path = os.path.join(
        PROJECT_ROOT,
        "settings.json"
    )

    settings = load_settings(
        settings_path
    )

    while True:

        option = show_menu()

        if option == 0:

            print("Exiting player.")

            break

        video_path = select_video(app)

        if not video_path:

            print("No video selected.")

            continue

        play_video_with_audio(
            video_path,
            option,
            settings,
            app
        )


# --------------------------------------------------
# RUN PLAYER
# --------------------------------------------------

if __name__ == "__main__":

    main()