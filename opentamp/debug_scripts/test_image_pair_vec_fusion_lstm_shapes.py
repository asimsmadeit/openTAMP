import os
import sys
import unittest

import numpy as np
import torch

# Allow running directly from the repository root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from opentamp.minimal_tamp.model_utils import (
    ImagePairVecFusionLSTMNetCrossEntropy,
    ImagePairVecFusionLSTMNetMSE,
)


IMG_SHAPE = (3, 64, 64)
VEC_DIM = 3
ACTION_COUNT = 2
OUTPUT_DIM = 6
BATCH_SIZE = 8
SEQ_LEN = 14
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_sequence(batch_size: int, seq_len: int, *, device=DEVICE, dtype=torch.float32):
    """Synthetic sequences: action one-hot switches mid-seq; task_change=1 on first step of segment 2."""
    img_dim = int(np.prod(IMG_SHAPE))
    total_dim = 2 * img_dim + VEC_DIM

    # Random image pixels (flattened pair)
    seq = torch.randn(batch_size, seq_len, total_dim, device=device, dtype=dtype)

    split = max(1, seq_len // 2)
    vec = torch.zeros(batch_size, seq_len, VEC_DIM, device=device, dtype=dtype)
    vec[:, :split, 0] = 1.0
    if split < seq_len:
        vec[:, split:, 1] = 1.0
        vec[:, split, 2] = 1.0  # task_change flag (matches rollout: boundary row)

    seq[..., -VEC_DIM:] = vec
    return seq


def make_hidden_tuple(model, batch_size: int, *, device=DEVICE, dtype=torch.float32):
    """Build a four-tuple of hidden states in the expected (layers, batch, hidden) format."""
    low_layers = model.low_lstm.num_layers
    low_hidden = model.low_lstm.hidden_size
    high_layers = model.high_lstm.num_layers
    high_hidden = model.high_lstm.hidden_size

    low_h = torch.zeros(low_layers, batch_size, low_hidden, device=device, dtype=dtype)
    low_c = torch.zeros_like(low_h)
    high_h = torch.zeros(high_layers, batch_size, high_hidden, device=device, dtype=dtype)
    high_c = torch.zeros_like(high_h)
    return low_h, low_c, high_h, high_c


class ImagePairVecFusionLSTMShapeTests(unittest.TestCase):
    @staticmethod
    def _assert_shapes(model, output, hidden, batch_size, seq_len):
        """Check both the sequence output shape and the hidden tuple shapes."""
        expected_out = (batch_size, seq_len, OUTPUT_DIM)
        low_expected = (
            model.low_lstm.num_layers,
            batch_size,
            model.low_lstm.hidden_size,
        )
        high_expected = (
            model.high_lstm.num_layers,
            batch_size,
            model.high_lstm.hidden_size,
        )

        assert tuple(output.shape) == expected_out, (
            f"{model.__class__.__name__} output shape {tuple(output.shape)} "
            f"!= expected {expected_out}"
        )

        low_h, low_c, high_h, high_c = hidden
        assert tuple(low_h.shape) == low_expected, (
            f"{model.__class__.__name__} low_h shape {tuple(low_h.shape)} "
            f"!= expected {low_expected}"
        )
        assert tuple(low_c.shape) == low_expected, (
            f"{model.__class__.__name__} low_c shape {tuple(low_c.shape)} "
            f"!= expected {low_expected}"
        )
        assert tuple(high_h.shape) == high_expected, (
            f"{model.__class__.__name__} high_h shape {tuple(high_h.shape)} "
            f"!= expected {high_expected}"
        )
        assert tuple(high_c.shape) == high_expected, (
            f"{model.__class__.__name__} high_c shape {tuple(high_c.shape)} "
            f"!= expected {high_expected}"
        )
    def test_forward_with_hidden_tuple_sequence(self):
        """Ensure both policies accept a provided hidden tuple for multi-step sequences."""
        for model_cls in (ImagePairVecFusionLSTMNetMSE, ImagePairVecFusionLSTMNetCrossEntropy):
            model = model_cls(IMG_SHAPE, VEC_DIM, OUTPUT_DIM, action_count=ACTION_COUNT, task_change_dim=1).to(DEVICE).eval()
            seq = make_sequence(BATCH_SIZE, SEQ_LEN)
            hidden_in = make_hidden_tuple(model, BATCH_SIZE)

            with torch.no_grad():
                output, hidden_out = model(
                    seq,
                    is_sequential=True,
                    hidden_cell_tuple=hidden_in,
                    return_tuple=True,
                    sequence_predict=True,
                )

            print(
                f"{model_cls.__name__} sequence output: {tuple(output.shape)}, "
                f"low_h: {tuple(hidden_out[0].shape)}, high_h: {tuple(hidden_out[2].shape)}"
            )
            self._assert_shapes(model, output, hidden_out, BATCH_SIZE, SEQ_LEN)

    def test_forward_with_hidden_tuple_length_one(self):
        """Cover the length-1 path with an explicit hidden tuple to debug shape handling."""
        for model_cls in (ImagePairVecFusionLSTMNetMSE, ImagePairVecFusionLSTMNetCrossEntropy):
            model = model_cls(IMG_SHAPE, VEC_DIM, OUTPUT_DIM, action_count=ACTION_COUNT, task_change_dim=1).to(DEVICE).eval()
            seq = make_sequence(batch_size=1, seq_len=1)
            hidden_in = make_hidden_tuple(model, batch_size=1)

            with torch.no_grad():
                output, hidden_out = model(
                    seq,
                    is_sequential=True,
                    hidden_cell_tuple=hidden_in,
                    return_tuple=True,
                    sequence_predict=True,
                )
            
            print(
                f"{model_cls.__name__} length-1 output: {tuple(output.shape)}, "
                f"low_h: {tuple(hidden_out[0].shape)}, high_h: {tuple(hidden_out[2].shape)}"
            )
            self._assert_shapes(model, output, hidden_out, batch_size=1, seq_len=1)


if __name__ == "__main__":
    torch.manual_seed(0)
    unittest.main()

