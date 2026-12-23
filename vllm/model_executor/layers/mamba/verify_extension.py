# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extension point for verifying non-chain drafts on linear-attention layers.

GDN layers verify speculative tokens as a chain: row `i` of a request
continues from row `i - 1`, each row writes its convolution and recurrent
states to `state_indices[req, i]`, and the next step resumes from row
`num_accepted_tokens - 1`. A draft tree needs row `i` to continue from another
earlier row instead, which the in-tree kernels cannot express.

A speculator that verifies trees sets `verify_extension` on each
`QwenGatedDeltaNetAttention` layer after the target model is loaded. The
layer's `_forward_core` then hands the spec-decode rows of every forward to
`LinearAttnVerifyExtension.forward_spec_rows` instead of running its own
convolution and recurrence on them. Without an extension nothing changes.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GDNSpecRows:
    """The spec-decode rows of one GDN layer's forward.

    `T` is the number of spec-decode tokens and `B` the number of their
    requests (a CUDA graph batch may pad `B`, as for the in-tree kernels).
    Heads and dims are per tensor-parallel rank.
    """

    layer_name: str
    """The layer's prefix, its key in the forward context."""
    mixed_qkv: torch.Tensor
    """`[T, conv_dim]` convolution input (the q, k and v columns). May be a
    view whose row stride is larger than `conv_dim`."""
    a: torch.Tensor
    """`[T, num_v_heads]` decay gate input. May be a strided view."""
    b: torch.Tensor
    """`[T, num_v_heads]` beta gate input. May be a strided view."""
    conv_state: torch.Tensor
    """`[num_slots, conv_dim, state_len]` convolution states, as the in-tree
    `causal_conv1d_update` reads them."""
    conv_weight: torch.Tensor
    """`[conv_dim, kernel_size]`."""
    conv_bias: torch.Tensor | None
    activation: str | None
    ssm_state: torch.Tensor
    """`[num_slots, num_v_heads, head_v_dim, head_k_dim]` recurrent states."""
    A_log: torch.Tensor
    """`[num_v_heads]`, not necessarily float32."""
    dt_bias: torch.Tensor
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    state_indices: torch.Tensor
    """`[B, max_query_len]`: the state slot of each row of each request. May
    be a row-strided view."""
    num_accepted_tokens: torch.Tensor
    """`[B]`: request `b` starts from `state_indices[b, n - 1]`."""
    query_start_loc: torch.Tensor
    """`[B + 1]`: the rows of each request in `mixed_qkv`."""
    out: torch.Tensor
    """`[T, num_v_heads, head_v_dim]`, written by the extension."""
    beta_scale: float = 1.0
    """The in-tree kernels use `beta = beta_scale * sigmoid(b)`."""


class LinearAttnVerifyExtension:
    """Runs the convolution and the recurrence of a layer's spec-decode rows in
    place of the in-tree chain kernels.

    State layout contract (the in-tree chain one): row `i` of request `b`
    stores its convolution and recurrent states at `state_indices[b, i]`, and
    the initial state of request `b` is at
    `state_indices[b, num_accepted_tokens[b] - 1]`. A tree verifier keeps that
    layout and must move the accepted path's states into chain order before
    the next step.
    """

    def forward_spec_rows(self, rows: GDNSpecRows) -> None:
        """Write the attention output of every spec-decode row to `rows.out`
        and every row's states as described above. Called for every forward
        with spec-decode rows, CUDA graph captures included."""
        raise NotImplementedError
