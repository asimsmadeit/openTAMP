"""
Test DualRateLSTM: verify slow-stream fires at correct stride boundaries,
and that the module produces correct output shapes with episode resets.
"""

import torch
from opentamp.baselines.custom_models import DualRateLSTM


def test_slow_fires_at_stride_boundaries():
    """
    T=30, B=2, D=64, stride=10, step_counters=[0..29].
    Slow should fire at t ∈ {0, 10, 20} for both batch elements.
    """
    T, B, D = 30, 2, 64
    stride = 10
    lstm = DualRateLSTM(input_size=D, fast_hidden_size=256, slow_hidden_size=256, stride=stride)

    x = torch.randn(T, B, D)
    h0 = torch.zeros(1, B, lstm.hidden_size)
    c0 = torch.zeros(1, B, lstm.hidden_size)
    # All episodes start at t=0
    episode_starts = torch.zeros(T, B)
    episode_starts[0, :] = 1.0
    # Step counters: 0, 1, 2, ..., 29 for both envs
    step_counters = torch.arange(T).unsqueeze(1).expand(T, B)

    output, (h_out, c_out) = lstm(x, (h0, c0), episode_starts, step_counters)

    # Shape checks
    assert output.shape == (T, B, 512), f"output shape: {output.shape}"
    assert h_out.shape == (1, B, 512), f"h_out shape: {h_out.shape}"
    assert c_out.shape == (1, B, 512), f"c_out shape: {c_out.shape}"

    # Slow fire mask check
    mask = lstm._last_slow_fire_mask  # (T, B) bool
    assert mask.shape == (T, B)

    expected_fire_steps = {0, 10, 20}
    for t in range(T):
        for b in range(B):
            if t in expected_fire_steps:
                assert mask[t, b].item(), f"slow should fire at t={t}, b={b}"
            else:
                assert not mask[t, b].item(), f"slow should NOT fire at t={t}, b={b}"

    print("test_slow_fires_at_stride_boundaries: PASSED")


def test_episode_reset_resets_counter():
    """
    Episode resets mid-sequence. After reset, step counter restarts from 0,
    so slow should fire again at the reset point.
    """
    T, B, D = 25, 1, 32
    stride = 10
    lstm = DualRateLSTM(input_size=D, fast_hidden_size=128, slow_hidden_size=128, stride=stride)

    x = torch.randn(T, B, D)
    h0 = torch.zeros(1, B, lstm.hidden_size)
    c0 = torch.zeros(1, B, lstm.hidden_size)

    # Episode starts at t=0, resets at t=15
    episode_starts = torch.zeros(T, B)
    episode_starts[0, :] = 1.0
    episode_starts[15, :] = 1.0

    # Step counters: 0..14, then 0..9 (reset at t=15)
    step_counters = torch.zeros(T, B, dtype=torch.long)
    for t in range(T):
        if t < 15:
            step_counters[t, :] = t
        else:
            step_counters[t, :] = t - 15

    output, _ = lstm(x, (h0, c0), episode_starts, step_counters)

    mask = lstm._last_slow_fire_mask
    # Expected fires: t=0 (step 0), t=10 (step 10), t=15 (step 0 after reset)
    expected = {0, 10, 15}
    for t in range(T):
        if t in expected:
            assert mask[t, 0].item(), f"slow should fire at t={t}"
        else:
            assert not mask[t, 0].item(), f"slow should NOT fire at t={t}"

    print("test_episode_reset_resets_counter: PASSED")


def test_output_changes_at_slow_updates():
    """
    Verify slow hidden actually changes at fire steps and is held constant between them.
    """
    T, B, D = 20, 1, 16
    stride = 10
    lstm = DualRateLSTM(input_size=D, fast_hidden_size=64, slow_hidden_size=64, stride=stride)

    x = torch.randn(T, B, D)
    h0 = torch.zeros(1, B, lstm.hidden_size)
    c0 = torch.zeros(1, B, lstm.hidden_size)
    episode_starts = torch.zeros(T, B)
    episode_starts[0, :] = 1.0
    step_counters = torch.arange(T).unsqueeze(1).expand(T, B)

    output, _ = lstm(x, (h0, c0), episode_starts, step_counters)

    # Extract slow portion of output: last 64 dims
    slow_out = output[:, 0, 64:]  # (T, 64)

    # Between fires (t=1..9), slow hidden should be constant
    for t in range(2, 10):
        assert torch.allclose(slow_out[t], slow_out[1], atol=1e-6), \
            f"slow should be constant at t={t} (between fires)"

    # At t=10, slow should change
    assert not torch.allclose(slow_out[10], slow_out[9], atol=1e-6), \
        "slow should change at t=10 (fire step)"

    # Between fires (t=11..19), slow should be constant again
    for t in range(12, 20):
        assert torch.allclose(slow_out[t], slow_out[11], atol=1e-6), \
            f"slow should be constant at t={t} (between fires)"

    print("test_output_changes_at_slow_updates: PASSED")


def test_gradient_flows_through_both_streams():
    """Verify gradients reach both fast and slow LSTM parameters."""
    D = 16
    lstm = DualRateLSTM(input_size=D, fast_hidden_size=32, slow_hidden_size=32, stride=5)

    x = torch.randn(10, 2, D, requires_grad=True)
    h0 = torch.zeros(1, 2, lstm.hidden_size)
    c0 = torch.zeros(1, 2, lstm.hidden_size)
    ep = torch.zeros(10, 2)
    ep[0, :] = 1.0
    sc = torch.arange(10).unsqueeze(1).expand(10, 2)

    output, _ = lstm(x, (h0, c0), ep, sc)
    loss = output.sum()
    loss.backward()

    for name, param in lstm.named_parameters():
        assert param.grad is not None, f"no gradient for {name}"
        assert param.grad.abs().sum() > 0, f"zero gradient for {name}"

    print("test_gradient_flows_through_both_streams: PASSED")


if __name__ == "__main__":
    test_slow_fires_at_stride_boundaries()
    test_episode_reset_resets_counter()
    test_output_changes_at_slow_updates()
    test_gradient_flows_through_both_streams()
    print("\nAll DualRateLSTM tests passed.")
