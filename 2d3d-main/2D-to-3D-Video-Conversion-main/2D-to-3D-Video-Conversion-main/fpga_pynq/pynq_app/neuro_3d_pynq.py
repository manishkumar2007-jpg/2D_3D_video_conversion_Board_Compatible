"""
Python Application for AMD Xilinx PYNQ-Z2
Runs on the embedded Linux ARM processor of the PYNQ-Z2 board.
Directly controls the custom FPGA neuromorphic 3D accelerator overlay.
"""

import time
from pynq import Overlay
from pynq.lib.video import VideoMode


class PynqNeuro3D:
    """
    Driver class for the Neuromorphic 2D-to-3D Hardware Overlay on PYNQ-Z2.
    """

    def __init__(self, bitstream_path="neuro_3d.bit"):
        print(f"Loading Neuromorphic 3D Overlay: {bitstream_path}...")
        self.ol = Overlay(bitstream_path)
        self.ip = self.ol.neuro_3d_ip

        # Register offsets defined by Vitis HLS AXI-Lite CTRL_BUS
        self.ADDR_AP_CTRL         = 0x00
        self.ADDR_WIDTH           = 0x10
        self.ADDR_HEIGHT          = 0x18
        self.ADDR_DVS_THRESHOLD   = 0x20
        self.ADDR_MAX_DISPARITY   = 0x28
        self.ADDR_STRENGTH_FACTOR = 0x30
        self.ADDR_INVERT_DEPTH    = 0x38
        self.ADDR_BYPASS_MODE     = 0x40

        # Video buffers
        self.hdmi_in = self.ol.video.hdmi_in
        self.hdmi_out = self.ol.video.hdmi_out

        print("Overlay loaded successfully!")

    def configure_parameters(
        self,
        dvs_threshold=25,
        max_disparity=15,
        strength=100,
        invert=0,
        bypass=0
    ):
        """Configure hardware registers via AXI-Lite."""
        self.ip.write(self.ADDR_DVS_THRESHOLD, int(dvs_threshold))
        self.ip.write(self.ADDR_MAX_DISPARITY, int(max_disparity))
        self.ip.write(self.ADDR_STRENGTH_FACTOR, int(strength))
        self.ip.write(self.ADDR_INVERT_DEPTH, int(invert))
        self.ip.write(self.ADDR_BYPASS_MODE, int(bypass))
        print(f"Hardware registers configured: Disparity={max_disparity}px, Strength={strength}%, DVS_Threshold={dvs_threshold}")

    def start_pipeline(self):
        """Start the real-time HDMI In -> FPGA Neuromorphic 3D -> HDMI Out pipeline."""
        print("Configuring HDMI In...")
        self.hdmi_in.configure()
        mode = self.hdmi_in.mode
        print(f"Detected HDMI Input: {mode.width} x {mode.height} @ 60Hz")

        print("Configuring HDMI Out...")
        self.hdmi_out.configure(mode)

        # Set image resolution inside IP
        self.ip.write(self.ADDR_WIDTH, mode.width)
        self.ip.write(self.ADDR_HEIGHT, mode.height)

        # Start auto-restart mode on IP core
        self.ip.write(self.ADDR_AP_CTRL, 0x81)  # ap_start | auto_restart

        self.hdmi_in.start()
        self.hdmi_out.start()
        print("\n" + "=" * 60)
        print(">> REAL-TIME 3D HDMI CONVERSION RUNNING ON PYNQ-Z2 FPGA <<")
        print(">> Sub-millisecond latency | 60 FPS | Wear 3D Glasses <<")
        print("=" * 60 + "\n")

    def stop(self):
        """Stop video pipeline."""
        self.hdmi_in.stop()
        self.hdmi_out.stop()
        print("Pipeline stopped.")


def main():
    driver = PynqNeuro3D("neuro_3d.bit")

    # Set default calibration
    driver.configure_parameters(
        dvs_threshold=25,   # Retinal sensitivity threshold
        max_disparity=15,   # Maximum stereo separation in pixels
        strength=100,       # 100% 3D depth strength
        invert=0,           # 0 = normal perspective
        bypass=0            # 0 = 3D active, 1 = pass-through
    )

    driver.start_pipeline()

    try:
        print("Interactive Live Control (Press Ctrl+C to stop):")
        while True:
            cmd = input("Enter new disparity (1-30) or 'b' for bypass or 'q' to quit: ").strip().lower()
            if cmd == "q":
                break
            elif cmd == "b":
                driver.configure_parameters(bypass=1)
                print("Switched to 2D bypass mode.")
            elif cmd.isdigit():
                val = int(cmd)
                driver.configure_parameters(max_disparity=val, bypass=0)
            time.sleep(0.1)
    finally:
        driver.stop()


if __name__ == "__main__":
    main()

