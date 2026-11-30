import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:

    def __init__(self, device=None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"Loading depth model on {self.device.upper()}...")

        model_name = "depth-anything/Depth-Anything-V2-Small-hf"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        print("Depth model loaded.")

    def estimate(self, frame):
        """Estimate depth for a single BGR OpenCV frame."""
        depths = self.estimate_batch([frame])
        return depths[0]

    def estimate_batch(self, frames):
        """Estimate depth for a batch of BGR OpenCV frames."""
        if not frames:
            return []

        target_sizes = [(f.shape[0], f.shape[1]) for f in frames]
        rgb_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]

        inputs = self.processor(images=rgb_frames, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = self.model(**inputs)
            post_processed = self.processor.post_process_depth_estimation(
                outputs,
                target_sizes=target_sizes
            )

        results = []
        for item in post_processed:
            depth = item["predicted_depth"].cpu().numpy().astype(np.float32)
            depth = cv2.normalize(depth, None, 0.0, 1.0, cv2.NORM_MINMAX)
            depth = np.clip(depth, 0.0, 1.0)
            results.append(depth)

        return results
