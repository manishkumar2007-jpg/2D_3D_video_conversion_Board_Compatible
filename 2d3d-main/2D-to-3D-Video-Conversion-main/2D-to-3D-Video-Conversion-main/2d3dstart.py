"""
2D to 3D Video Conversion & Player Launcher
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def main():
    while True:
        print("\n" + "=" * 55)
        print("     2D TO 3D ANAGLYPH VIDEO CONVERSION SUITE")
        print("=" * 55)
        print("1. Online Real-Time 3D Player (Instant 30 FPS, Zero Delay)")
        print("2. Play Converted 3D MP4 Video (Smooth 30 FPS)")
        print("3. Convert 2D Video to 3D MP4 using AI (Offline with Audio)")
        print("4. Neuromorphic 3D Research Suite (DVS Events + SNN)")
        print("5. Calibrate 3D Depth & Strength (Visual GUI)")
        print("6. Quick 3D Single-Frame Test")
        print("7. Real-Time 3D Player (Automatically supports videos with/without audio)")
        print("8. Exit")
        print("=" * 55)

        choice = input("Select an option [1-8]: ").strip()

        if choice == "1":
            from player.player import select_video, play_online_realtime_3d
            from core.settings import load_settings

            v = select_video()

            if not v:
                v = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")

            s = load_settings()

            print(f"\nStarting Online Real-Time 3D Playback for: {os.path.basename(v)}...")

            play_online_realtime_3d(v, s)

        elif choice == "2":
            from player.player import select_video, play_converted_video

            v = select_video()

            if not v:
                sample_3d = os.path.join(PROJECT_ROOT, "videos", "sample_3d.mp4")
                sample_neuro = os.path.join(PROJECT_ROOT, "videos", "sample_neuro_3d.mp4")

                if os.path.exists(sample_3d):
                    v = sample_3d
                elif os.path.exists(sample_neuro):
                    v = sample_neuro
                else:
                    v = os.path.join(PROJECT_ROOT, "videos", "sample.mp4")

            print(f"\nPlaying Converted 3D Video: {os.path.basename(v)}...")

            play_converted_video(v)

        elif choice == "3":
            from convert_video import main as convert_main
            convert_main()

        elif choice == "4":
            from neuro.neuro_player import main as neuro_main
            neuro_main()

        elif choice == "5":
            from PySide6.QtWidgets import QApplication
            from calibration.calibration import CalibrationWindow

            app = QApplication.instance()

            if app is None:
                app = QApplication(sys.argv)

            window = CalibrationWindow()
            window.show()

            app.exec()

        elif choice == "6":
            import test_3d

        elif choice == "7":
            from player.player_with_audio import main as audio_player_main
            audio_player_main()

        elif choice in ("8", "q", "exit"):
            print("Goodbye!")
            break

        else:
            print("Invalid option. Please choose 1 to 8.")


if __name__ == "__main__":
    main()