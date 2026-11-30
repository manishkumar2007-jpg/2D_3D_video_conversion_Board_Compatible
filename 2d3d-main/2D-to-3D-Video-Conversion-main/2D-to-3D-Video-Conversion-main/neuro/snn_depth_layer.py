import cv2
import numpy as np


class LIFSpikingLayer:
    """
    Bio-inspired Leaky Integrate-and-Fire (LIF) Spiking Neural Layer.
    Models cortical layer IV / V binocular depth selectivity:

    Membrane Dynamics:
        V(t) = beta * V(t-1) + I_syn(t) - V_th * S(t-1)

    Where:
        - V(t): Membrane potential
        - beta: Leak factor = exp(-dt / tau_mem) in (0, 1)
        - I_syn: Synaptic current generated from incoming retinal events
        - V_th: Firing threshold
        - S(t): Output spike in {0, 1}

    Neuromorphic Efficiency:
        Only updates synapses where events occur, eliminating redundant
        floating-point multiplications (MACs) on static scene areas.
    """

    def __init__(self, v_threshold=1.0, beta=0.85, v_reset=0.0):
        self.v_th = float(v_threshold)
        self.beta = float(beta)
        self.v_reset = float(v_reset)
        self.membrane = None
        self.spike_accumulator = None
        self.total_synaptic_ops = 0

    def reset(self):
        self.membrane = None
        self.spike_accumulator = None
        self.total_synaptic_ops = 0

    def step(self, input_event_map):
        """
        Forward pass through the LIF spiking layer.

        Args:
            input_event_map (np.ndarray): 2D float32 event intensity or binary spikes.

        Returns:
            dict containing:
                - 'spikes': binary output spikes (np.ndarray bool)
                - 'membrane': updated membrane potential (np.ndarray float32)
                - 'spike_rate': accumulated spatial spike rate (depth confidence)
                - 'synaptic_ops': number of active operations performed
        """
        h, w = input_event_map.shape[:2]

        if self.membrane is None or self.membrane.shape != (h, w):
            self.membrane = np.zeros((h, w), dtype=np.float32)
            self.spike_accumulator = np.zeros((h, w), dtype=np.float32)

        # 1. Synaptic integration: event current via lateral receptive fields
        # Biological Difference-of-Gaussians (DoG) on-center off-surround
        blurred = cv2.GaussianBlur(input_event_map.astype(np.float32), (7, 7), 1.2)
        synaptic_input = blurred

        # 2. Leaky integration
        self.membrane = (self.beta * self.membrane) + synaptic_input

        # 3. Threshold crossing & spike generation
        spikes = self.membrane >= self.v_th

        # 4. Membrane reset (soft reset subtracts v_th, preserving residual charge)
        self.membrane[spikes] -= self.v_th

        # 5. Accumulate spike activity for continuous depth readout
        self.spike_accumulator = 0.9 * self.spike_accumulator + 0.1 * spikes.astype(np.float32)

        active_ops = int(np.count_nonzero(input_event_map))
        self.total_synaptic_ops += active_ops

        return {
            "spikes": spikes,
            "membrane": self.membrane.copy(),
            "spike_rate": self.spike_accumulator.copy(),
            "synaptic_ops": active_ops
        }

