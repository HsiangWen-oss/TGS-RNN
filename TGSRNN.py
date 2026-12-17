"""TGS-RNN: Time-Gated Scan Recurrent Neural Network (PyTorch).

Implements the base architecture and optional causal convolution and complex
rotation described in the Scan-CfC research plan, equations (15)--(24).

    from TGSRNN import TGSRNN
    model = TGSRNN(input_size=10, hidden_size=64)
    y, h_last = model(u, dt)  # u: [B,T,10], dt: [B,T]

The recurrent state is real by default. With rotation enabled, its first and
second halves are the real and imaginary components of H/2 complex states.
This is a recurrent feature extractor, not a task-specific prediction head.
"""

import warnings

import torch
from torch import nn
from torch.nn import functional as F

__all__ = ["TGSRNN"]


def _activation(name):
    choices = {"silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh,
               "gelu": nn.GELU, "identity": nn.Identity}
    try:
        return choices[name.lower()]()
    except (KeyError, AttributeError):
        raise ValueError(f"Unsupported activation: {name!r}; choose {tuple(choices)}") from None


def _mlp(input_size, output_size, units, layers, activation):
    """layers = number of hidden layers; 0 gives a single linear map."""
    modules = []
    width = input_size
    for _ in range(layers):
        modules.extend([nn.LazyLinear(units) if width is None else nn.Linear(width, units),
                        _activation(activation)])
        width = units
    modules.append(nn.LazyLinear(output_size) if width is None else nn.Linear(width, output_size))
    return nn.Sequential(*modules)


def _multiply(a, b, rotation):
    """Elementwise real or complex multiplication in packed real form."""
    if not rotation:
        return a * b
    ar, ai = a.chunk(2, dim=-1)
    br, bi = b.chunk(2, dim=-1)
    return torch.cat((ar * br - ai * bi, ar * bi + ai * br), dim=-1)


def _parallel_scan(a, b, h0, rotation):
    """Inclusive Hillis--Steele scan of affine maps, in chronological order.

    (A_r, B_r) o (A_l, B_l) = (A_r A_l, A_r B_l + B_r).
    O(log T) scan stages; O(T log T) total elementwise work per state feature.
    No in-place updates: gradients propagate through every scan stage.
    """
    offset = 1
    while offset < a.size(1):
        right_a = a[:, offset:]
        left_a = a[:, :-offset]
        next_a = _multiply(right_a, left_a, rotation)
        next_b = _multiply(right_a, b[:, :-offset], rotation) + b[:, offset:]
        a = torch.cat((a[:, :offset], next_a), dim=1)
        b = torch.cat((b[:, :offset], next_b), dim=1)
        offset *= 2
    return _multiply(a, h0.unsqueeze(1), rotation) + b


def _sequential(a, b, h0, rotation):
    """Reference recurrence using exactly the same transition coefficients."""
    states = []
    h = h0
    for t in range(a.size(1)):
        h = _multiply(a[:, t], h, rotation) + b[:, t]
        states.append(h)
    return torch.stack(states, dim=1)


class TGSRNN(nn.Module):
    """Input-dependent affine recurrence for irregularly sampled sequences.

    Args:
        input_size: Number of input features. None infers it on first forward.
        hidden_size: Number of real output/state features; even for rotation.
        backbone_units: Width of each hidden layer in the coefficient networks.
        backbone_layers: Number of hidden layers in each coefficient network.
        activation: Hidden activation for the coefficient networks.
        batch_first: True for [B,T,D], False for [T,B,D].
        return_sequences: True returns (sequence, h_last); False returns h_last.
        use_parallel_scan: Use Hillis--Steele instead of sequential recurrence.
        use_causal_conv: Add a v5.5-style causal context correction to the
            rotation angle only. Requires use_rotation to have an effect.
        causal_channels: Conv output channels; defaults to backbone_units.
        causal_kernel_size: Number of input events in the causal window.
        causal_activation: Activation after the causal convolution.
        use_rotation: Use input-dependent complex state rotations (Eq. 17).
        learnable_initial_state: Learn a shared initial state, initialized to zero.
            False uses a fixed zero state. Explicit h0 overrides either setting.

    Time intervals must be elapsed durations, not absolute timestamps.
    This base model has no missing-value handling or observation-event mask.
    Prepare missing-value features and padding in the training pipeline.
    """

    def __init__(self, input_size=None, hidden_size=32, backbone_units=64,
                 backbone_layers=1, activation="silu", batch_first=True,
                 return_sequences=True, use_parallel_scan=True,
                 use_causal_conv=False, causal_channels=None,
                 causal_kernel_size=3, causal_activation="silu",
                 use_rotation=False, learnable_initial_state=True):
        super().__init__()
        if hidden_size < 1 or (use_rotation and hidden_size % 2):
            raise ValueError("hidden_size must be positive and even when rotation is enabled")
        if input_size is not None and input_size < 1:
            raise ValueError("input_size must be positive")
        if backbone_units < 1 or backbone_layers < 0:
            raise ValueError("backbone_units must be positive and backbone_layers nonnegative")
        if causal_kernel_size < 1 or (causal_channels is not None and causal_channels < 1):
            raise ValueError("causal_kernel_size and causal_channels must be positive")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.batch_first = batch_first
        self.return_sequences = return_sequences
        self.use_parallel_scan = use_parallel_scan
        self.use_causal_conv = use_causal_conv
        self.use_rotation = use_rotation
        self.learnable_initial_state = learnable_initial_state
        self.causal_kernel_size = causal_kernel_size

        # v5.5 causal context: [u, dt] -> left-padded convolution ->
        # additive rotation correction. Decay and candidate use raw u.
        self.causal_channels = backbone_units if causal_channels is None else causal_channels
        if use_causal_conv and not use_rotation:
            warnings.warn(
                "v5.5 causal convolution only affects rotation; "
                "use_causal_conv has no effect when use_rotation=False.",
                UserWarning, stacklevel=2,
            )
        if use_causal_conv and use_rotation:
            channels = self.causal_channels
            if input_size is None:
                self.causal_conv = nn.LazyConv1d(channels, causal_kernel_size)
            else:
                self.causal_conv = nn.Conv1d(input_size + 1, channels, causal_kernel_size)
            self.causal_activation = _activation(causal_activation)
            self.rotation_conv_proj = nn.Linear(channels, hidden_size // 2, bias=False)
            nn.init.zeros_(self.rotation_conv_proj.weight)
        else:
            self.causal_conv = None
            self.rotation_conv_proj = None

        # Original TGSRNN coefficient networks; candidate output is unchanged.
        self.dyn_net = _mlp(input_size, hidden_size, backbone_units, backbone_layers, activation)
        self.h_net = _mlp(input_size, hidden_size, backbone_units, backbone_layers, activation)

        # Shared, trainable initial state; zero initialization preserves the
        # original forward behavior before optimization. No random draws.
        if learnable_initial_state:
            self.init_state = nn.Parameter(torch.zeros(hidden_size))
        else:
            self.register_parameter("init_state", None)

    def _prepare_dt(self, dt, u):
        batch, steps = u.shape[:2]
        if dt is None:
            return u.new_ones(batch, steps, 1)
        dt = torch.as_tensor(dt, dtype=u.dtype, device=u.device)
        if dt.ndim not in (2, 3):
            raise ValueError("dt must have shape [B,T] or [B,T,1] (or time-first equivalents)")
        if not self.batch_first:
            dt = dt.transpose(0, 1)
        if dt.ndim == 2:
            dt = dt.unsqueeze(-1)
        if dt.shape != (batch, steps, 1):
            raise ValueError(f"dt must match the input batch/time dimensions; got {tuple(dt.shape)}")
        if not torch.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("dt must contain finite, nonnegative elapsed durations")
        return dt

    def _coefficients(self, u, dt):
        dynamics = self.dyn_net(u)
        candidate = self.h_net(u)

        if not self.use_rotation:
            # Eq. (15): x_t = alpha_t*x_(t-1) + (1-alpha_t)*h(I_t).
            alpha = torch.sigmoid(-dynamics * dt)
            return alpha, (1.0 - alpha) * candidate

        # Eq. (17): x_t = alpha_t*exp(i*theta_t)*x_(t-1)
        #                  + (1-alpha_t)*h(I_t).
        rate, theta = dynamics.chunk(2, dim=-1)
        if self.causal_conv is not None:
            context = torch.cat((u, dt), dim=-1).transpose(1, 2)
            context = F.pad(context, (self.causal_kernel_size - 1, 0))
            context = self.causal_activation(self.causal_conv(context)).transpose(1, 2)
            theta = theta + self.rotation_conv_proj(context)
        # Keep the original TGSRNN phase: no additional multiplication by dt.
        alpha = torch.sigmoid(-rate * dt)
        a = torch.cat((alpha * torch.cos(theta), alpha * torch.sin(theta)), dim=-1)
        # The same real gate weights both components of each complex state.
        b = (1.0 - alpha).repeat(1, 1, 2) * candidate
        return a, b

    def forward(self, u, dt=None, h0=None):
        """Return recurrent features and final hidden state (or final state only).

        u: [B,T,D] if batch_first=True, otherwise [T,B,D].
        dt: [B,T] or [B,T,1], matching u's axis order; None means unit steps.
        h0: optional [B,H] initial state; overrides the shared learnable state
            (or fixed zeros if learnable_initial_state=False).

        If dt=0, alpha=0.5 per the research plan; this is not an identity
        continuous-time flow. With causal convolution, each forward starts
        a new zero-padded convolution window (h0 does not carry input history).
        """
        if u.ndim != 3 or not u.is_floating_point():
            raise ValueError("u must be a floating point tensor with three dimensions")
        if not self.batch_first:
            u = u.transpose(0, 1)
        batch, steps, features = u.shape
        if steps == 0:
            raise ValueError("Input sequence must have at least one step")
        if self.input_size is not None and features != self.input_size:
            raise ValueError(f"Expected {self.input_size} input features, got {features}")
        dt = self._prepare_dt(dt, u)
        a, b = self._coefficients(u, dt)
        if h0 is None:
            if self.init_state is None:
                h0 = b.new_zeros(batch, self.hidden_size)
            else:
                h0 = self.init_state.to(b).unsqueeze(0).expand(batch, -1)
        else:
            if h0.shape != (batch, self.hidden_size):
                raise ValueError(f"h0 must have shape [{batch},{self.hidden_size}]")
            h0 = h0.to(device=b.device, dtype=b.dtype)
        scan = _parallel_scan if self.use_parallel_scan else _sequential
        states = scan(a, b, h0, self.use_rotation)
        h_last = states[:, -1]
        if not self.return_sequences:
            return h_last
        if not self.batch_first:
            states = states.transpose(0, 1)
        return states, h_last


def _self_test():
    """Run with `python TGSRNN.py` to check scan, causality and gradients."""
    torch.manual_seed(7)
    u = torch.randn(2, 11, 5)
    dt = torch.rand(2, 11) * 3
    h0 = torch.randn(2, 8)
    for rotation in (False, True):
        for conv in (False, True):
            if conv and not rotation:
                continue  # v5.5 conv is rotation-only
            model = TGSRNN(5, 8, use_rotation=rotation, use_causal_conv=conv)
            model.eval()
            y, last = model(u, dt, h0)
            model.use_parallel_scan = False
            ref, ref_last = model(u, dt, h0)
            torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(last, ref_last, atol=1e-6, rtol=1e-5)
            model.use_parallel_scan = True
            changed = u.clone()
            changed[:, 6:] += 10
            changed_dt = dt.clone()
            changed_dt[:, 6:] += 3
            y_changed, _ = model(changed, changed_dt, h0)
            torch.testing.assert_close(y[:, :6], y_changed[:, :6], atol=1e-6, rtol=1e-5)
            y.square().mean().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       for name, p in model.named_parameters() if name != "init_state")
            if conv:
                # Zero projection initially blocks gradients into convolution weights;
                # one optimizer step should unblock that path.
                assert model.rotation_conv_proj.weight.grad.abs().max() > 0
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                model(u, dt, h0)[0].square().mean().backward()
                assert model.causal_conv.weight.grad.abs().max() > 0
            print(f"rotation={rotation}, conv={conv}: max error={(y-ref).abs().max().item():.3e}; causality/gradients OK")

    # Verify default h0 is optimized and matches explicit h0 when supplied.
    model = TGSRNN(5, 8, use_rotation=True, use_causal_conv=True)
    assert torch.count_nonzero(model.init_state) == 0
    out, _ = model(u, dt)
    torch.testing.assert_close(out, model(u, dt, torch.zeros_like(h0))[0])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    out.square().mean().backward()
    assert model.init_state.grad.abs().max() > 0
    optimizer.step()
    assert torch.count_nonzero(model.init_state) > 0
    out, _ = model(u, dt)
    torch.testing.assert_close(out, model(u, dt, model.init_state.unsqueeze(0).expand(2, -1))[0])
    print("Learnable initial state: gradient and optimizer update OK")


if __name__ == "__main__":
    _self_test()
