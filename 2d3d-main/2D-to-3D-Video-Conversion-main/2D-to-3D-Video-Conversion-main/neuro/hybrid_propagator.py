import cv2
import numpy as np

from .neuromorphic_depth import NeuromorphicDepthEngine


class HybridNeuromorphicPropagator:
    """
    Hybrid Neuromorphic Depth Propagation.
    Combines:
    - Sparse Deep Learning Keyframes (High-accuracy spatial depth)
    - Neuromorphic Event Dynamics (High-speed microsecond temporal propagation)

    Workflow:
    - Runs Deep AI depth only once every N frames (e.g. every 15-30 frames).
    - In between keyframes, propagates depth using neuromorphic event motion parallax
      and temporal contrast at 60+ FPS without waiting for the heavy AI model.
    """

    def __init__(self, keyframe_interval=15, height=360, width=640):
        self.interval = int(keyframe_interval)
        self.engine = NeuromorphicDepthEngine(height=height, width=width)
        self.last_ai_depth = None
        self.frame_count = 0
        self.depth_estimator = None

    def reset(self):
        self.engine.reset()
        self.last_ai_depth = None
        self.frame_count = 0

    def _get_ai_estimator(self):
        if self.depth_estimator is None:
            from core.depth_estimator import DepthEstimator
            self.depth_estimator = DepthEstimator()
        return self.depth_estimator

    def process_frame(self, frame, force_keyframe=False):
        """
        Process a frame through the hybrid neuromorphic pipeline.

        Args:
            frame (np.ndarray): Input video frame.
            force_keyframe (bool): Force running full AI depth.

        Returns:
            dict containing:
                - 'depth': 2D float32 propagated depth map
                - 'is_keyframe': bool, whether AI ran this frame
                - 'event_frame': DVS visual spike representation
                - 'sparsity': % computation savings
        """
        is_keyframe = force_keyframe or (self.frame_count % self.interval == 0) or (self.last_ai_depth is None)
        self.frame_count += 1

        # 1. Always compute lightweight neuromorphic event dynamics (<3ms)
        neuro_out = self.engine.process_frame(frame)
        neuro_depth = neuro_out["depth"]

        if is_keyframe:
            # Run AI Depth Estimator on keyframe
            ai_est = self._get_ai_estimator()
            ai_depth = ai_est.estimate(frame)
            self.last_ai_depth = ai_depth.copy()
            final_depth = ai_depth
        else:
            # Propagate and fuse keyframe depth with active neuromorphic event dynamics
            # Regions with high event activity update dynamically; static areas stay stable
            time_surface = neuro_out["time_surface"]
            alpha = np.clip(time_surface * 0.6, 0.1, 0.5)

            # Fused propagated depth
            final_depth = (1.0 - alpha) * self.last_ai_depth + alpha * neuro_depth
            self.last_ai_depth = final_depth.copy()

        return {
            "depth": final_depth,
            "is_keyframe": is_keyframe,
            "event_frame": neuro_out["event_frame"],
            "time_surface": neuro_out["time_surface"],
            "sparsity": neuro_out["sparsity"]
        }

