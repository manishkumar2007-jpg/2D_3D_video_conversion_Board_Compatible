#!/usr/bin/env python3
"""Audio/video synchronized 2D-to-3D player for the PYNQ-Z2 Base Overlay.

Options:
  1. Real-time depth -> stereo -> red/cyan anaglyph
  2. Neuromorphic depth -> stereo -> red/cyan anaglyph
  3. Neuromorphic depth-map preview

Controls in a Linux terminal:
  P = pause/resume    R = restart    Q = quit

Audio uses the PYNQ-Z2 ADAU1761 Base Overlay driver in short PCM chunks.
The chunk boundary is the smallest pause/restart control interval; this is
necessary because the documented PYNQ AudioADAU1761 API has no seek/pause API.
"""

import argparse
import os
import queue
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tty
import termios
import wave

import cv2
import numpy as np

from pynq.overlays.base import BaseOverlay
from pynq.lib.video import VideoMode

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.realtime_depth import RealTimeDepthEngine
from core.stereo import depth_to_disparity, create_stereo_pair
from core.anaglyph import create_anaglyph
from core.temporal_smoothing import TemporalSmoother
from core.settings import load_settings
from neuro.neuromorphic_depth import NeuromorphicDepthEngine

AUDIO_RATE = 48000
AUDIO_CHANNELS = 2
AUDIO_SAMPLE_WIDTH = 3       # 24-bit PCM WAV; PYNQ stores samples in 32-bit words
AUDIO_CHUNK_MS = 100          # pause/restart response granularity (approximately)
AUDIO_CHUNK_FRAMES = AUDIO_RATE * AUDIO_CHUNK_MS // 1000


def _run_command(command):
    result = subprocess.run(command, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Command failed: {}".format(command[0]))
    return result.stdout.strip()


def extract_audio_to_wav(video_path, wav_path):
    """Extract first audio stream to the format accepted by PYNQ-Z2 audio."""
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise RuntimeError("FFmpeg and FFprobe are required for audio detection/extraction. "
                           "Install with: sudo apt install ffmpeg")

    streams = _run_command([
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=index", "-of", "csv=p=0", video_path,
    ])
    if not streams:
        return None

    _run_command([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-i", video_path, "-map", "0:a:0", "-vn",
        "-ac", str(AUDIO_CHANNELS), "-ar", str(AUDIO_RATE),
        "-c:a", "pcm_s24le", wav_path,
    ])
    with wave.open(wav_path, "rb") as wf:
        if (wf.getnchannels() != AUDIO_CHANNELS or
                wf.getframerate() != AUDIO_RATE or
                wf.getsampwidth() != AUDIO_SAMPLE_WIDTH):
            raise RuntimeError("FFmpeg did not produce stereo 48 kHz 24-bit PCM audio.")
        duration = wf.getnframes() / float(wf.getframerate())
    if duration <= 0:
        raise RuntimeError("The extracted audio track is empty.")
    return duration


def pcm24_to_pynq_words(raw_pcm):
    """Pack little-endian 24-bit PCM into PYNQ's padded 32-bit sample words."""
    if len(raw_pcm) % 3:
        raise ValueError("Invalid 24-bit PCM chunk length.")
    triples = np.frombuffer(raw_pcm, dtype=np.uint8).reshape(-1, 3)
    padded = np.zeros((triples.shape[0], 4), dtype=np.uint8)
    padded[:, :3] = triples
    return padded.view("<u4").reshape(-1).copy()


class AudioChunkPlayer(threading.Thread):
    """Chunked ADAU1761 playback with a sample-derived playback clock."""

    def __init__(self, audio_device, wav_path):
        super().__init__(daemon=True, name="PYNQ-Audio-Chunk-Player")
        self.audio_device = audio_device
        self.wav_path = wav_path
        self.stop_event = threading.Event()
        self.pause_request = threading.Event()
        self.resume_event = threading.Event()
        self.resume_event.set()
        self.restart_request = threading.Event()
        self.paused_event = threading.Event()
        self.restart_ack = threading.Event()
        self.finished_event = threading.Event()
        self.error = None
        self.lock = threading.Lock()
        self.completed_frames = 0
        self.active_start_frames = 0
        self.active_frames = 0
        self.active_started_at = None
        self.sample_rate = AUDIO_RATE
        self.finished_at = None
        self.tail_pause_started = None

    def position_seconds(self):
        with self.lock:
            frames = float(self.completed_frames)
            if self.active_started_at is not None:
                elapsed = max(0.0, time.monotonic() - self.active_started_at)
                frames = self.active_start_frames + min(
                    self.active_frames, elapsed * self.sample_rate
                )
            finished_at = self.finished_at
            tail_pause_started = self.tail_pause_started
        position = frames / float(self.sample_rate)
        # If the audio stream ends slightly before the video stream, let the
        # timeline continue silently from the exact end of the audio track.
        if finished_at is not None:
            tail_now = tail_pause_started if tail_pause_started is not None else time.monotonic()
            position += max(0.0, tail_now - finished_at)
        return position

    def pause(self):
        if self.stop_event.is_set():
            return
        if self.finished_event.is_set():
            with self.lock:
                if self.tail_pause_started is None and self.finished_at is not None:
                    self.tail_pause_started = time.monotonic()
            return
        self.pause_request.set()
        self.resume_event.clear()
        # PYNQ's blocking play() call completes the current short chunk first.
        self.paused_event.wait(timeout=(AUDIO_CHUNK_MS / 1000.0) + 1.0)

    def resume(self):
        if self.finished_event.is_set():
            with self.lock:
                if self.tail_pause_started is not None:
                    self.finished_at += time.monotonic() - self.tail_pause_started
                    self.tail_pause_started = None
            return
        self.pause_request.clear()
        self.paused_event.clear()
        self.resume_event.set()

    def restart(self):
        if self.finished_event.is_set() or self.stop_event.is_set():
            return
        self.restart_ack.clear()
        self.restart_request.set()
        self.resume_event.set()
        self.pause_request.clear()
        self.restart_ack.wait(timeout=(AUDIO_CHUNK_MS / 1000.0) + 2.0)

    def stop(self):
        self.stop_event.set()
        self.resume_event.set()
        self.restart_request.set()

    def run(self):
        try:
            with wave.open(self.wav_path, "rb") as wf:
                total_frames = wf.getnframes()
                while not self.stop_event.is_set():
                    if self.restart_request.is_set():
                        wf.setpos(0)
                        with self.lock:
                            self.completed_frames = 0
                            self.active_started_at = None
                            self.active_frames = 0
                        with self.lock:
                            self.finished_at = None
                            self.tail_pause_started = None
                        self.finished_event.clear()
                        self.restart_request.clear()
                        self.restart_ack.set()

                    if self.pause_request.is_set():
                        with self.lock:
                            self.active_started_at = None
                            self.active_frames = 0
                        self.paused_event.set()
                        while (self.pause_request.is_set() and
                               not self.stop_event.is_set() and
                               not self.restart_request.is_set()):
                            self.resume_event.wait(0.05)
                        self.paused_event.clear()
                        continue

                    if wf.tell() >= total_frames:
                        self.finished_event.set()
                        with self.lock:
                            if self.finished_at is None:
                                self.finished_at = time.monotonic()
                        self.resume_event.wait(0.05)
                        continue

                    start_frame = wf.tell()
                    count = min(AUDIO_CHUNK_FRAMES, total_frames - start_frame)
                    raw = wf.readframes(count)
                    if not raw:
                        self.finished_event.set()
                        continue
                    actual_frames = len(raw) // (AUDIO_CHANNELS * AUDIO_SAMPLE_WIDTH)
                    self.audio_device.buffer = pcm24_to_pynq_words(raw)
                    self.audio_device.sample_len = actual_frames

                    with self.lock:
                        self.active_start_frames = start_frame
                        self.active_frames = actual_frames
                        self.active_started_at = time.monotonic()
                    # AudioADAU1761.play() is blocking and returns after this
                    # chunk has been sent to the board's audio hardware.
                    self.audio_device.play()
                    with self.lock:
                        self.completed_frames = start_frame + actual_frames
                        self.active_started_at = None
                        self.active_frames = 0

                self.finished_event.set()
        except Exception as exc:
            self.error = exc
            self.finished_event.set()


class SoftwareClock:
    """Pauseable monotonic clock used for videos without an audio stream."""
    def __init__(self):
        self.anchor = time.monotonic()
        self.offset = 0.0
        self.paused = False

    def position_seconds(self):
        if self.paused:
            return self.offset
        return self.offset + time.monotonic() - self.anchor

    def pause(self):
        if not self.paused:
            self.offset = self.position_seconds()
            self.paused = True

    def resume(self):
        if self.paused:
            self.anchor = time.monotonic()
            self.paused = False

    def restart(self):
        self.offset = 0.0
        self.anchor = time.monotonic()


class VideoProcessor(threading.Thread):
    """Produce timestamped 3D frames into a bounded queue."""
    def __init__(self, video_path, option, engines, settings, fps, frame_queue):
        super().__init__(daemon=True, name="PYNQ-Video-Processor")
        self.video_path = video_path
        self.option = option
        self.engines = engines
        self.settings = settings
        self.fps = fps
        self.frame_queue = frame_queue
        self.stop_event = threading.Event()
        self.restart_request = threading.Event()
        self.generation_lock = threading.Lock()
        self.generation = 0
        self.finished = False
        self.error = None

    def request_restart(self):
        with self.generation_lock:
            self.generation += 1
        self.restart_request.set()

    def current_generation(self):
        with self.generation_lock:
            return self.generation

    def run(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise RuntimeError("OpenCV could not open video: " + self.video_path)
            smoother = TemporalSmoother(alpha=float(self.settings.get("temporal_smoothing", 0.7)))
            frame_index = 0
            while not self.stop_event.is_set():
                if self.restart_request.is_set():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_index = 0
                    smoother = TemporalSmoother(alpha=float(self.settings.get("temporal_smoothing", 0.7)))
                    self.restart_request.clear()
                generation = self.current_generation()
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.finished = True
                    # Keep the worker alive so R can restart even after EOF.
                    while not self.stop_event.is_set() and not self.restart_request.wait(0.05):
                        pass
                    if self.stop_event.is_set():
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_index = 0
                    smoother = TemporalSmoother(alpha=float(self.settings.get("temporal_smoothing", 0.7)))
                    self.restart_request.clear()
                    self.finished = False
                    continue
                timestamp = frame_index / self.fps
                elapsed = timestamp
                output = build_option_frame(
                    self.option, frame, self.engines, smoother, self.settings, elapsed
                )
                if self.stop_event.is_set() or generation != self.current_generation():
                    continue
                item = (timestamp, output, generation)
                while not self.stop_event.is_set() and generation == self.current_generation():
                    try:
                        self.frame_queue.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                frame_index += 1
        except Exception as exc:
            self.error = exc
        finally:
            if cap is not None:
                cap.release()
            self.finished = True


def make_output_frame(hdmi_out, image):
    canvas = hdmi_out.newframe()
    canvas[:] = 0
    fh, fw = canvas.shape[:2]
    ih, iw = image.shape[:2]
    scale = min(fw / float(iw), fh / float(ih))
    dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0, y0 = (fw - dw) // 2, (fh - dh) // 2
    if canvas.ndim != 3 or canvas.shape[2] < 3:
        raise RuntimeError("Unexpected HDMI framebuffer format: {}".format(canvas.shape))
    canvas[y0:y0 + dh, x0:x0 + dw, :3] = resized
    return canvas


def initialize_engines(option, width, height):
    engines = {"width": width, "height": height}
    if option == 1:
        engines["realtime"] = RealTimeDepthEngine(height=height, width=width)
    elif option in (2, 3):
        engines["neuromorphic"] = NeuromorphicDepthEngine(height=height, width=width)
    else:
        raise ValueError("Option must be 1, 2, or 3.")
    return engines


def build_option_frame(option, frame, engines, smoother, settings, elapsed):
    width, height = engines["width"], engines["height"]
    small = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    if option == 1:
        depth = smoother.apply(engines["realtime"].estimate(small))
        disparity = depth_to_disparity(
            depth,
            maximum_disparity=int(settings.get("maximum_disparity", 15)),
            strength=float(settings.get("3d_strength", 1.0)),
            invert=bool(settings.get("depth_inversion", False)),
        )
        left, right = create_stereo_pair(small, disparity)
        output = create_anaglyph(left, right)
        label = "OPTION 1 - REAL-TIME 3D"
    elif option == 2:
        result = engines["neuromorphic"].process_frame(small, timestamp_sec=elapsed)
        depth = smoother.apply(result["depth"])
        disparity = depth_to_disparity(
            depth,
            maximum_disparity=int(settings.get("maximum_disparity", 15)),
            strength=float(settings.get("3d_strength", 1.0)),
            invert=bool(settings.get("depth_inversion", False)),
        )
        left, right = create_stereo_pair(small, disparity)
        output = create_anaglyph(left, right)
        label = "OPTION 2 - NEUROMORPHIC 3D"
    elif option == 3:
        result = engines["neuromorphic"].process_frame(small, timestamp_sec=elapsed)
        depth = smoother.apply(result["depth"])
        depth_view = cv2.applyColorMap(np.clip(depth * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        output = np.hstack((small, depth_view))
        label = "OPTION 3 - DEPTH PREVIEW"
    else:
        raise ValueError("Option must be 1, 2, or 3.")
    cv2.rectangle(output, (0, max(0, output.shape[0] - 25)),
                  (output.shape[1], output.shape[0]), (0, 0, 0), -1)
    cv2.putText(output, "{}  {:05.1f}s".format(label, elapsed),
                (8, output.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (0, 255, 255), 1, cv2.LINE_AA)
    return output


def _clear_queue(frame_queue):
    while True:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            return


def _read_key():
    if not sys.stdin.isatty():
        return None
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if ready:
        return sys.stdin.read(1).lower()
    return None


def play_pynq_option(video_path, option=1, max_processing_width=320,
                     bitfile="base.bit", hdmi_width=640, hdmi_height=480):
    video_path = os.path.abspath(os.path.expanduser(video_path))
    if not os.path.isfile(video_path):
        raise FileNotFoundError("Video file not found: " + video_path)
    if option not in (1, 2, 3):
        raise ValueError("Choose option 1, 2, or 3.")
    if max_processing_width < 160:
        raise ValueError("max_processing_width must be at least 160.")

    settings = load_settings(os.path.join(PROJECT_ROOT, "settings.json"))
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open video: " + video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    if source_width <= 0 or source_height <= 0:
        raise RuntimeError("Could not read video dimensions.")

    proc_width = min(max_processing_width, source_width)
    proc_height = max(1, int(source_height * proc_width / source_width))
    engines = initialize_engines(option, proc_width, proc_height)

    temp_dir = tempfile.mkdtemp(prefix="pynq_synced_3d_")
    wav_path = os.path.join(temp_dir, "audio_48k_stereo_s24.wav")
    base = None
    hdmi_out = None
    processor = None
    audio_player = None
    old_terminal = None
    frame_queue = queue.Queue(maxsize=4)
    user_paused = False
    buffering_paused = False
    generation = 0
    pending = None
    last_displayed_timestamp = 0.0
    silent_clock = SoftwareClock()

    try:
        print("Inspecting audio track...")
        audio_duration = extract_audio_to_wav(video_path, wav_path)
        audio_enabled = audio_duration is not None
        print("Audio: {}".format("PYNQ-Z2 headphone output" if audio_enabled else "none (silent video)"))

        print("Loading PYNQ-Z2 Base Overlay...")
        base = BaseOverlay(bitfile)
        hdmi_out = base.video.hdmi_out
        hdmi_out.configure(VideoMode(hdmi_width, hdmi_height, 24, 60))
        hdmi_out.start()

        processor = VideoProcessor(video_path, option, engines, settings, fps, frame_queue)
        processor.start()

        print("Waiting for first processed frame...")
        while pending is None:
            if processor.error:
                raise RuntimeError("Video processing failed: {}".format(processor.error))
            try:
                pending = frame_queue.get(timeout=0.1)
            except queue.Empty:
                if processor.finished:
                    raise RuntimeError("No video frames could be processed.")

        ts, first_frame, generation = pending
        hdmi_out.writeframe(make_output_frame(hdmi_out, first_frame))
        last_displayed_timestamp = ts
        pending = None

        if audio_enabled:
            audio_player = AudioChunkPlayer(base.audio, wav_path)
            audio_player.start()
            # Give the worker a moment to enter its first hardware chunk.
            deadline = time.monotonic() + 3.0
            while (audio_player.position_seconds() == 0 and
                   not audio_player.finished_event.is_set() and time.monotonic() < deadline):
                time.sleep(0.005)
            if audio_player.error:
                raise RuntimeError("PYNQ audio playback failed: {}".format(audio_player.error))
        else:
            silent_clock.restart()

        print("\nPYNQ-Z2 playback started")
        print("Option: {} | Input: {} | Processing: {}x{} | FPS: {:.2f}".format(
            option, video_path, proc_width, proc_height, fps))
        print("Controls: P = pause/resume | R = restart | Q = quit")
        print("Audio chunk size: {} ms (pause/restart take effect at a chunk boundary).\n".format(AUDIO_CHUNK_MS))

        if sys.stdin.isatty():
            fd = sys.stdin.fileno()
            old_terminal = termios.tcgetattr(fd)
            tty.setcbreak(fd)

        while True:
            key = _read_key()
            if key == "q":
                break
            if key == "p":
                user_paused = not user_paused
                if user_paused:
                    if audio_player:
                        audio_player.pause()
                    else:
                        silent_clock.pause()
                    print("Paused.")
                else:
                    if audio_player:
                        audio_player.resume()
                    else:
                        silent_clock.resume()
                    print("Resumed.")
            elif key == "r":
                print("Restarting from the beginning...")
                _clear_queue(frame_queue)
                pending = None
                last_displayed_timestamp = 0.0
                processor.request_restart()
                if audio_player:
                    audio_player.restart()
                else:
                    silent_clock.restart()
                user_paused = False
                buffering_paused = False
                # Discard any queued frames from the previous generation.
                generation = processor.current_generation()

            if processor.error:
                raise RuntimeError("Video processing failed: {}".format(processor.error))
            if audio_player and audio_player.error:
                raise RuntimeError("PYNQ audio playback failed: {}".format(audio_player.error))

            if user_paused:
                time.sleep(0.01)
                continue

            # Get the next timestamped frame, preserving a future frame in
            # pending until the common playback clock reaches its PTS.
            if pending is None:
                try:
                    pending = frame_queue.get(timeout=0.01)
                except queue.Empty:
                    if processor.finished and frame_queue.empty():
                        if not audio_player or audio_player.finished_event.is_set():
                            break
                    if not buffering_paused and not processor.finished:
                        buffering_paused = True
                        if audio_player:
                            audio_player.pause()
                        else:
                            silent_clock.pause()
                    time.sleep(0.005)
                    continue

            if pending[2] != processor.current_generation():
                pending = None
                continue

            if buffering_paused:
                buffering_paused = False
                if audio_player:
                    audio_player.resume()
                else:
                    silent_clock.resume()

            clock_seconds = (audio_player.position_seconds() if audio_player
                             else silent_clock.position_seconds())
            pending_ts, pending_frame, pending_generation = pending
            if pending_ts > clock_seconds + 0.006:
                time.sleep(0.002)
                continue

            newest = pending
            pending = None
            while True:
                try:
                    candidate = frame_queue.get_nowait()
                except queue.Empty:
                    break
                if candidate[2] != processor.current_generation():
                    continue
                if candidate[0] <= clock_seconds + 0.006:
                    newest = candidate
                else:
                    pending = candidate
                    break

            if newest[2] == processor.current_generation():
                hdmi_out.writeframe(make_output_frame(hdmi_out, newest[1]))
                last_displayed_timestamp = newest[0]

            if audio_player and audio_player.finished_event.is_set() and processor.finished and frame_queue.empty() and pending is None:
                break
            if not audio_player and processor.finished and frame_queue.empty() and pending is None:
                # Let the final frame remain visible for one frame interval.
                if silent_clock.position_seconds() >= last_displayed_timestamp + (1.0 / fps):
                    break

        print("Playback ended.")

    finally:
        if old_terminal is not None:
            try:
                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_terminal)
            except Exception:
                pass
        if processor is not None:
            processor.stop_event.set()
            processor.join(timeout=3.0)
        if audio_player is not None:
            audio_player.stop()
            audio_player.join(timeout=3.0)
        if hdmi_out is not None:
            try:
                hdmi_out.stop()
            except Exception:
                pass
        shutil.rmtree(temp_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Synchronized PYNQ-Z2 2D-to-3D player")
    parser.add_argument("video", nargs="?", help="Video path")
    parser.add_argument("--option", type=int, choices=(1, 2, 3), help="Processing option")
    parser.add_argument("--max-width", type=int, default=320,
                        help="Processing width cap; try 240 or 160 if the board is slow")
    parser.add_argument("--bitfile", default="base.bit", help="PYNQ Base Overlay bitfile")
    args = parser.parse_args()
    if args.max_width < 160:
        parser.error("--max-width must be at least 160")

    option = args.option
    if option is None:
        print("\n========== PYNQ-Z2 2D-TO-3D PLAYER ==========")
        print("1. Real-time 3D conversion")
        print("2. Neuromorphic 3D conversion")
        print("3. Neuromorphic depth-map preview")
        print("0. Exit")
        try:
            option = int(input("Select option: ").strip())
        except (ValueError, EOFError):
            parser.error("Enter 0, 1, 2, or 3")
        if option == 0:
            return
        if option not in (1, 2, 3):
            parser.error("Choose 0, 1, 2, or 3")

    video_path = args.video
    if not video_path:
        video_path = input("Video path: ").strip().strip('"').strip("'")
    if not video_path:
        parser.error("A video path is required")
    try:
        play_pynq_option(video_path, option, args.max_width, args.bitfile)
    except KeyboardInterrupt:
        print("\nPlayback interrupted.")


if __name__ == "__main__":
    main()
