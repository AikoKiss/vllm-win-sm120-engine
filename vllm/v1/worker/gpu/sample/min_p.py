# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _min_p_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        max_val = tl.max(tl.maximum(logits, max_val))
    max_val = max_val.to(tl.float32)  # type: ignore

    threshold = max_val + tl.log(min_p)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        logits = tl.where(logits < threshold, float("-inf"), logits)
        tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


def apply_min_p(
    logits: torch.Tensor, expanded_idx_mapping: torch.Tensor, min_p: torch.Tensor
) -> None:
    num_tokens, vocab_size = logits.shape
    BLOCK_SIZE = 1024
    _min_p_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        min_p,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )


@triton.jit
def _draft_min_p_pre_temp_kernel(
    logits_ptr,
    logits_stride,
    idx_mapping_ptr,
    temperature_ptr,
    min_p_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    """Apply exact min_p mask to pre-temperature draft logits in-place.

    CUDA-graph safe: rows with idx_mapping < 0, temperature <= 0, or min_p <= 0
    exit immediately. Masks tokens with logit < max_logit + T * log(min_p) to
    -inf so both draft sampling and cached draft_logits match the target's
    min_p support exactly (100% lossless under rejection sampling).
    """
    row = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(idx_mapping_ptr + row)
    if req_state_idx < 0:
        return
    temp = tl.load(temperature_ptr + req_state_idx).to(tl.float32)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if temp <= 0.0 or min_p <= 0.0:
        return

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        vals = tl.load(
            logits_ptr + row * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        max_val = tl.max(tl.maximum(vals, max_val))
    threshold = max_val + temp * tl.log(min_p)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        vals = tl.load(
            logits_ptr + row * logits_stride + block,
            mask=mask,
            other=float("-inf"),
        )
        vals_f32 = vals.to(tl.float32)
        vals = tl.where(vals_f32 < threshold, float("-inf"), vals)
        tl.store(logits_ptr + row * logits_stride + block, vals, mask=mask)


def apply_draft_min_p_pre_temp(
    logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    min_p: torch.Tensor,
) -> None:
    num_tokens, vocab_size = logits.shape
    _draft_min_p_pre_temp_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        idx_mapping,
        temperature,
        min_p,
        vocab_size,
        BLOCK_SIZE=1024,
    )
