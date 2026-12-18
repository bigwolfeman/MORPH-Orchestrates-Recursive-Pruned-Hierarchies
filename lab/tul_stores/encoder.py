"""Causal context for TUL compression, shared by fixed and learned schedules.

The logit at token index t may close the record ending at exclusive index
t + 1. The caller chooses which outputs to publish to the cyclic model.
No decision or decoder reset modifies the encoder's running state.
"""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _scan(keep: Tensor, write: Tensor, initial: Tensor) -> Tensor:
    """Inclusive affine scan. Linear work, logarithmic dependency depth.

    Compose adjacent token pairs to get the states after odd indices.
    The previous odd state then supplies each even index's input. An
    unpaired final token reads the final odd state. No division by the
    cumulative retention is required, even for long contexts.
    """
    n = write.size(1)
    if n == 1:
        return write + keep * initial[:, None]
    right = keep[:, 1::2]
    odd = _scan(
        right * keep[:, :-1:2],
        write[:, 1::2] + right * write[:, :-1:2],
        initial,
    )
    previous = torch.cat((initial[:, None], odd if n % 2 else odd[:, :-1]), dim=1)
    even = write[:, ::2] + keep[:, ::2] * previous
    pairs = torch.stack((even[:, : n // 2], odd), dim=2).flatten(1, 2)
    return torch.cat((pairs, even[:, -1:]), dim=1) if n % 2 else pairs


class ContextEncoder(nn.Module):
    """Input-dependent diagonal recurrence before the existing chunk projection.

    Input embeddings have shape [batch, time, dim]. Recurrence and boundary
    logits use fp32. The context has the input dtype and scale. Retain only
    the returned [batch, hidden] state to continue on another chunk.
    """

    def __init__(
        self,
        dim: int,
        hidden: int,
        *,
        update_bias: float = -1.0,
        residual_scale: float = 0.25,
        eps: float = 1e-6,
    ):
        super().__init__()
        if dim < 1 or hidden < 1 or eps <= 0:
            raise ValueError("positive input width, hidden width and epsilon required")
        if not all(math.isfinite(v) for v in (update_bias, residual_scale, eps)):
            raise ValueError("nonfinite context encoder parameter")
        self.dim = dim
        self.hidden = hidden
        self.residual_scale = residual_scale
        self.eps = eps
        self.project = nn.Linear(dim, 2 * hidden)
        self.output = nn.Linear(hidden, dim, bias=False)
        self.boundary = nn.Linear(2 * hidden, 1)
        nn.init.zeros_(self.project.bias[:hidden])
        nn.init.constant_(self.project.bias[hidden:], update_bias)
        nn.init.zeros_(self.boundary.bias)

    def forward(
        self, x: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim != 3 or x.size(-1) != self.dim or x.size(1) == 0 or not x.is_floating_point():
            raise ValueError("expected floating [batch, nonempty time, dim] embeddings")
        if state is None:
            state = x.new_zeros((x.size(0), self.hidden), dtype=torch.float32)
        elif (
            state.shape != (x.size(0), self.hidden)
            or state.dtype != torch.float32
            or state.device != x.device
        ):
            raise ValueError("expected fp32 [batch, hidden] state on input device")

        # Use a per-token scale so the residual remains proportional to the
        # embedding, including when a pretrained token table is fine-tuned.
        raw = x.float()
        rms = (raw.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
        value, update = self.project((raw / rms).to(x.dtype)).float().chunk(2, dim=-1)
        candidate = value.tanh()
        gate = update.sigmoid()
        hidden = _scan(1 - gate, gate * candidate, state)
        normed = F.rms_norm(hidden, (self.hidden,), eps=self.eps)
        offset = self.output(normed.to(x.dtype))
        context = (raw + self.residual_scale * rms * offset.float()).to(x.dtype)
        # The boundary head can use both accumulated information and the
        # mismatch with the current token. The caller owns the compute price.
        with torch.autocast(x.device.type, enabled=False):
            features = torch.cat((hidden, candidate - hidden), dim=-1)
            logits = F.linear(
                features, self.boundary.weight.float(), self.boundary.bias.float()
            ).squeeze(-1)
        # A view into hidden would pin the entire prefill buffer for decoding.
        return context, logits, hidden[:, -1].clone()

    def step(
        self, x: Tensor, state: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Consume one committed token per row and return its closing logit."""
        if x.ndim != 2:
            raise ValueError("expected [batch, dim] embeddings for one step")
        context, logits, state = self(x[:, None], state)
        return context[:, 0], logits[:, 0], state
