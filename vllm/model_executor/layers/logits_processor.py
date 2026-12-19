# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

import os
from collections.abc import Callable
from functools import cache

import torch
import torch.nn.functional as F

from vllm import envs
from vllm.triton_utils import tl, triton
from vllm.config import get_current_vllm_config
from vllm.distributed import (
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer

logger = init_logger(__name__)


@cache
def _flashinfer_topk() -> Callable[..., tuple[torch.Tensor, torch.Tensor]] | None:
    """FlashInfer's radix top-k, or None for torch.topk.

    The top-k spans the vocabulary, where the radix kernel is about twice
    torch.topk.
    """
    if not envs.VLLM_USE_FLASHINFER_TOPK:
        logger.info_once(
            "VLLM_USE_FLASHINFER_TOPK=0; vocab-parallel top-k uses torch.topk."
        )
        return None
    if not current_platform.is_cuda():
        return None
    if not has_flashinfer():
        logger.info_once(
            "flashinfer is unavailable; vocab-parallel top-k uses torch.topk, "
            "at roughly half the speed."
        )
        return None
    from flashinfer import top_k

    return top_k


@triton.jit
def _fused_scale_softcap_inplace_kernel(
    x_ptr,
    n_elements,
    pre_scale,
    post_scale,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    z = x * pre_scale
    # Numerically exact tanh in fp32 via exp: tanh(z) = (e^(2z)-1)/(e^(2z)+1)
    # Clamped for |z| > 10 where tanh(z) == +/-1.0 in fp32
    abs_z = tl.abs(z)
    e = tl.exp(-2.0 * abs_z)
    t = tl.where(z >= 0.0, (1.0 - e) / (1.0 + e), (e - 1.0) / (1.0 + e))
    out = t * post_scale
    tl.store(x_ptr + offs, out, mask=mask)


def fused_scale_softcap_inplace(
    logits: torch.Tensor,
    pre_scale: float,
    post_scale: float,
) -> torch.Tensor:
    """In-place fused `post_scale * tanh(logits * pre_scale)` with zero temp VRAM."""
    if not logits.is_cuda or not logits.is_contiguous():
        return torch.tanh(logits * pre_scale) * post_scale
    n = logits.numel()
    if n == 0:
        return logits
    block = 1024
    grid = (triton.cdiv(n, block),)
    _fused_scale_softcap_inplace_kernel[grid](
        logits, n, float(pre_scale), float(post_scale), BLOCK_SIZE=block
    )
    return logits


@cache
def _has_fast_topk_sm120() -> bool:
    return (
        current_platform.is_cuda()
        and os.getenv("VLLM_WIN_FAST_TOPK", "1") != "0"
        and hasattr(torch.ops._C, "fast_topk_sm120")
    )


def _get_or_init_screened_bf16_head(
    lm_head: VocabParallelEmbedding,
    *,
    force: bool = False,
) -> object | None:
    """Lazily cache a bit-exact INT8-screened BF16 LM head when opted in
    (`VLLM_WIN_SCREENED_LM_HEAD=1` or `force=True` for greedy MTP drafting)."""
    cached = getattr(lm_head, "_screened_bf16_head", False)
    if cached is not False:
        return cached
    if not force and os.getenv("VLLM_WIN_SCREENED_LM_HEAD", "0") != "1":
        return None
    if (
        not hasattr(torch.ops._C, "bf16_screened_lm_head_argmax")
        or not hasattr(lm_head, "weight")
        or not lm_head.weight.is_cuda
        or lm_head.weight.dtype != torch.bfloat16
        or not lm_head.weight.is_contiguous()
        or lm_head.weight.ndim != 2
        or lm_head.weight.shape[1] % 16 != 0
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    # Require >= 2.5x shadow VRAM free so we never crowd KV cache on tight GPUs.
    shadow_bytes = lm_head.weight.numel() + lm_head.weight.shape[0] * 8
    free_bytes, _ = torch.cuda.mem_get_info(lm_head.weight.device)
    if free_bytes < int(shadow_bytes * 2.5):
        lm_head._screened_bf16_head = None
        return None
    from vllm.models.qwen4_exp.nvidia.screened_lm_head import ScreenedBF16LMHead

    head = ScreenedBF16LMHead(lm_head.weight)
    lm_head._screened_bf16_head = head
    logger.info_once(
        "Enabled bit-exact Cauchy-Schwarz INT8-screened BF16 LM head (%dx%d).",
        lm_head.weight.shape[0],
        lm_head.weight.shape[1],
    )
    return head


def preinit_screened_bf16_head(lm_head: VocabParallelEmbedding) -> bool:
    """Eagerly build the INT8 shadow before KV sizing & CUDA graph capture."""
    return _get_or_init_screened_bf16_head(lm_head, force=True) is not None


def _topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    impl = _flashinfer_topk()
    if impl is not None and scores.is_cuda:
        return impl(scores, k, sorted=True, deterministic=True)
    if (
        scores.is_cuda
        and _has_fast_topk_sm120()
        and 1 <= k <= 64
        and scores.ndim == 2
        and scores.shape[1] >= k
        and scores.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        s_contig = scores.contiguous()
        out_vals = torch.empty(
            (s_contig.shape[0], k), dtype=s_contig.dtype, device=s_contig.device
        )
        out_ids = torch.empty(
            (s_contig.shape[0], k), dtype=torch.int64, device=s_contig.device
        )
        torch.ops._C.fast_topk_sm120(s_contig, out_vals, out_ids, k)
        return out_vals, out_ids
    return torch.topk(scores, k, dim=-1)


# --8<-- [start:logits_processor]
@PluggableLayer.register("logits_processor")
class LogitsProcessor(PluggableLayer):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # --8<-- [end:logits_processor]

    def __init__(
        self,
        vocab_size: int,
        org_vocab_size: int | None = None,
        scale: float = 1.0,
        logits_as_input: bool = False,
        soft_cap: float | None = None,
    ) -> None:
        """Args:
        scale: A scaling factor to apply to the logits.

        """
        super().__init__()
        self.scale = scale
        self.vocab_size = vocab_size
        # Whether the input is logits (default is hidden states).
        self.logits_as_input = logits_as_input
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
        # Soft cap the logits. Used in Gemma 2.
        self.soft_cap = soft_cap
        # Whether to use gather or all-gather to gather the logits.
        self.use_all_gather = current_platform.use_all_gather()
        # Dtype of the lm_head projection. Defaults to the model dtype; an
        # fp32 head (via `--hf-overrides '{"head_dtype": "float32"}'`) is
        # required for RL training-inference consistency.
        model_config = get_current_vllm_config().model_config
        self.head_dtype = model_config.head_dtype if model_config is not None else None

    def forward(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(
                hidden_states, lm_head, embedding_bias, skip_gather
            )
        if logits is not None:
            if self.soft_cap is not None:
                logits = fused_scale_softcap_inplace(
                    logits,
                    pre_scale=1.0 / self.soft_cap,
                    post_scale=self.soft_cap * self.scale,
                )
            elif self.scale != 1.0:
                logits *= self.scale
        return logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """gather/all-gather the logits tensor across model parallel group."""
        if self.use_all_gather:
            # Gather is not supported for some devices such as TPUs.
            # Use all-gather instead.
            # NOTE(woosuk): Here, the outputs of every device should not be None
            # because XLA requires strict SPMD among all devices. Every device
            # should execute the same operations after gathering the logits.
            logits = tensor_model_parallel_all_gather(logits)
        else:
            # None may be returned for rank > 0
            logits = tensor_model_parallel_gather(logits)
        return logits

    def _apply_head(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Project hidden states through the lm_head, honoring head_dtype."""
        if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
            return lm_head.quant_method.apply(
                lm_head, hidden_states, bias=embedding_bias
            )

        # A quant config that excludes lm_head hands out UnquantizedLinearMethod
        # rather than UnquantizedEmbeddingMethod, so accept both: either way the
        # weight is plain and `lm_head.weight` can be cast directly.
        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            raise ValueError(
                "A head_dtype different from the model dtype is only "
                "supported for an unquantized lm_head."
            )
        if (
            self.head_dtype == torch.float32
            and (current_platform.is_cuda() or current_platform.is_rocm())
            and hidden_states.is_cuda
        ):
            # Accumulate the projection directly into fp32. This avoids
            # materializing an fp32 copy of the lm_head weight on every step,
            # unlike casting both operands. `torch.mm(out_dtype=...)` only
            # supports fp32 output for fp16/bf16 inputs, and is only
            # implemented for CUDA and ROCm (the latter via the non-Lt GEMM
            # path); other platforms fall back to the cast path below.
            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            logits = torch.mm(flat, lm_head.weight.t(), out_dtype=self.head_dtype)
            if embedding_bias is not None:
                logits = logits + embedding_bias.to(self.head_dtype)
            return logits.reshape(*hidden_states.shape[:-1], -1)
        return F.linear(
            hidden_states.to(self.head_dtype),
            lm_head.weight.to(self.head_dtype),
            embedding_bias.to(self.head_dtype) if embedding_bias is not None else None,
        )

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
        skip_gather: bool = False,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        if skip_gather:
            return logits

        # Gather logits for TP
        if lm_head.tp_size > 1:
            logits = self._gather_logits(logits)

        # Remove paddings in vocab (if any).
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return logits

    def _mask_outside_vocab(
        self, logits: torch.Tensor, lm_head: VocabParallelEmbedding
    ) -> None:
        """Mask this shard's padding and any head rows past ``org_vocab_size``.

        A head shared with another model can have rows past this processor's
        vocabulary, as ``_get_logits`` drops them.
        """
        shard_indices = lm_head.shard_indices
        if shard_indices.num_org_vocab_padding > 0:
            logits[..., -shard_indices.num_org_vocab_padding :] = -float("inf")
        cutoff = self.org_vocab_size - shard_indices.org_vocab_start_index
        if cutoff < logits.shape[-1]:
            logits[..., max(cutoff, 0) :] = -float("inf")

    def get_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel argmax without all-gathering full logits.

        Each TP rank computes local argmax, then only the (value, index) pairs
        are gathered and reduced. Communication: O(batch * 2 * tp_size) vs
        O(batch * vocab_size).
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = lm_head.tp_size

        if (
            embedding_bias is None
            and tp_size == 1
            and self.head_dtype in (None, torch.float32)
            and isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.numel() > 0
            and (hidden_states.numel() // hidden_states.shape[-1]) <= 32
            and lm_head.shard_indices.num_org_vocab_padding == 0
            and self.org_vocab_size == lm_head.weight.shape[0]
        ):
            screened = _get_or_init_screened_bf16_head(lm_head)
            if screened is not None:
                ids, _ = screened.greedy_argmax(hidden_states)
                return ids.view(*hidden_states.shape[:-1])

        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        if self.soft_cap is not None:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale

        self._mask_outside_vocab(logits, lm_head)

        local_max_vals, local_max_indices = logits.max(dim=-1)

        # Convert shard-local indices to global vocab indices.
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        global_indices = local_max_indices + vocab_start

        if tp_size == 1:
            return global_indices

        # All-gather (value, index) pairs, then reduce to global argmax.
        # Use float32 to avoid bf16 precision loss on large vocab indices.
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        # [batch, 2] -> [batch, 2 * tp_size]
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def get_top_k_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        k: int,
        embedding_bias: torch.Tensor | None = None,
        *,
        return_log_probs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vocab-parallel top-k without all-gathering full logits.

        The `get_top_tokens` reduction widened from one token to k, returning
        the values as well as the global ids. Communication is
        O(batch * 2k * tp_size) rather than O(batch * vocab_size).

        With return_log_probs, values use the full-vocabulary log-partition.

        Otherwise scale and soft cap are applied to the k selected values rather than
        the whole vocabulary; both are monotonic, so the selection is the same
        and only k entries are touched.
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local top-k reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )

        if (
            not return_log_probs
            and embedding_bias is None
            and lm_head.tp_size == 1
            and self.head_dtype is None
            and isinstance(
                lm_head.quant_method,
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and 1 <= k <= 64
            and hidden_states.numel() > 0
            and (hidden_states.numel() // hidden_states.shape[-1]) <= 32
            and lm_head.shard_indices.num_org_vocab_padding == 0
            and self.org_vocab_size == lm_head.weight.shape[0]
        ):
            screened = _get_or_init_screened_bf16_head(lm_head)
            if screened is not None:
                ids, values = screened.exact_topk(hidden_states, k)
                if hidden_states.ndim > 2:
                    lead = hidden_states.shape[:-1]
                    ids = ids.view(*lead, k)
                    values = values.view(*lead, k)
                if self.scale != 1.0:
                    values = values * self.scale
                if self.soft_cap is not None:
                    values = torch.tanh(values / self.soft_cap) * self.soft_cap
                return ids, values

        logits = self._apply_head(lm_head, hidden_states, embedding_bias)
        if return_log_probs:
            if self.soft_cap is not None:
                logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
            if self.scale != 1.0:
                logits = logits * self.scale

        self._mask_outside_vocab(logits, lm_head)

        if return_log_probs:
            log_partition = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
            if lm_head.tp_size > 1:
                log_partition = torch.logsumexp(
                    tensor_model_parallel_all_gather(log_partition, dim=-1),
                    dim=-1,
                    keepdim=True,
                )

        values, ids = _topk(logits, k)
        # Convert shard-local indices to global vocab indices.
        ids = ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index

        if lm_head.tp_size > 1:
            values = tensor_model_parallel_all_gather(values, dim=-1)
            ids = tensor_model_parallel_all_gather(ids, dim=-1)
            values, selected = _topk(values, k)
            ids = ids.gather(-1, selected)

        values = values.float()
        if return_log_probs:
            return ids, values - log_partition
        if self.scale != 1.0:
            values = values * self.scale
        if self.soft_cap is not None:
            values = torch.tanh(values / self.soft_cap) * self.soft_cap
        return ids, values

    def extra_repr(self) -> str:
        s = f"vocab_size={self.vocab_size}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", scale={self.scale}, logits_as_input={self.logits_as_input}"
        return s
