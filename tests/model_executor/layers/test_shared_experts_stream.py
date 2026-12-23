# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
    SharedExpertsOrder,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_inline_shared_expert_replays_inside_conditional_graph():
    """With the aux stream disabled, a shared expert can be captured inside a
    CUDA graph conditional node, which cannot join a stream forked outside."""
    graph = torch.cuda.CUDAGraph()
    if not hasattr(graph, "begin_capture_to_if_node"):
        pytest.skip("requires conditional CUDA graph support")
    parallel = SimpleNamespace(
        enable_eplb=False, all2all_backend=None, use_fi_nvl_two_sided_kernels=False
    )
    shared = SharedExperts(
        torch.nn.Identity(),
        cast(FusedMoEConfig, SimpleNamespace(moe_parallel_config=parallel)),
        enable_dbo=False,
        mk_can_overlap_shared_experts=lambda: False,
    )
    shared.disable_aux_stream()
    x = torch.arange(4, dtype=torch.float32, device="cuda").reshape(1, 4)
    output = torch.zeros_like(x)
    condition = torch.ones((), dtype=torch.bool, device="cuda")
    with torch.cuda.graph(graph):
        graph.begin_capture_to_if_node(condition)
        assert not shared.maybe_forward_async(x)
        shared(x, SharedExpertsOrder.NO_OVERLAP)
        output.copy_(shared.output)
        graph.end_capture_to_conditional_node()

    graph.replay()
    torch.testing.assert_close(output, x)
    condition.zero_()
    output.fill_(-1)
    graph.replay()
    torch.testing.assert_close(output, torch.full_like(x, -1))
