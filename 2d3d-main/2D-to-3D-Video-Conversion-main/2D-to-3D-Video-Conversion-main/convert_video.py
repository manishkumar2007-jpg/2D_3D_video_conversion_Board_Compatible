import os
import sys
import argparse

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from core.converter import convert_2d_to_3d_video
from core.settings import load_settings


def select_input_video():
    """Prompt file picker if no file passed."""
    try:
        from PySide6.QtWidgets import QApplication, QFileDialog
        app = QApplication.instance()
        if app is None:
            app = QApplication(sys.argv)

        file_path, _ = QFileDialog.getOpenFileName(
            None,
            "Select 2D Video to Convert to 3D",
            os.path.join(PROJECT_ROOT, "videos"),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm)"
        )
        return file_path
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Convert 2D Video to 3D Anaglyph Video (.mp4) with Audio"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        help="Path to input 2D video (default: opens file picker or sample.mp4)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Path for converted 3D video (default: <name>_3d.mp4)"
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=4,
        help="Batch size for AI depth estimation (default: 4)"
    )
    parser.add_argument(
        "--resolution", "-r",
        type=str,
        default=None,
        help="Optional target resolution, e.g. 640x360 or 1280x720 (default: original resolution)"
    )
    parser.add_argument(
        "--max-frames", "-m",
        type=int,
        default=None,
        help="Optional maximum number of frames to convert (for quick test)"
    )
    parser.add_argument(
        "--play", "-p",
        action="store_true",
        help="Automatically play converted 3D video when finished"
    )

    args = parser.parse_args()

    input_path = args.input
    if not input_path:
        input_path = select_input_video()

    if not input_path:
        # Check default sample video
        sample_path = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")
        if os.path.exists(sample_path):
            print(f"No video selected. Using default sample: {sample_path}")
            input_path = sample_path
        else:
            print("No video selected. Exiting.")
            return

    target_size = None
    if args.resolution:
        try:
            w, h = map(int, args.resolution.lower().split("x"))
            target_size = (w, h)
        except Exception:
            print(f"Warning: Invalid resolution format '{args.resolution}'. Using original resolution.")

    settings = load_settings()

    out_file = convert_2d_to_3d_video(
        input_path=input_path,
        output_path=args.output,
        settings=settings,
        batch_size=args.batch_size,
        target_size=target_size,
        max_frames=args.max_frames
    )

    if args.play:
        print("\nLaunching 3D Player for converted video...")
        from player.player import play_video
        play_video(out_file)


if __name__ == "__main__":
    main()
