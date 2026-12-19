# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warmup kernels used during model execution.
This is useful specifically for JIT'ed kernels as we don't want JIT'ing to
happen during model execution.
"""

import gc
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.warmup.attention_warmup import (
    mixed_batch_attention_warmup,
)
from vllm.model_executor.warmup.b12x_warmup import b12x_warmup
from vllm.model_executor.warmup.cutedsl_warmup import cutedsl_warmup
from vllm.model_executor.warmup.deep_gemm_warmup import deep_gemm_warmup
from vllm.model_executor.warmup.flashinfer_autotune_cache import (
    resolve_flashinfer_autotune_v2_root,
    resolve_rank_flashinfer_autotune_file,
    use_flashinfer_autotune_v2,
)
from vllm.model_executor.warmup.flashinfer_sparse_mla_warmup import (
    autotune_hisparse_flashinfer_attention,
    deepseek_v4_sparse_mla_attention_warmup,
    flashinfer_sparse_mla_decode_autotune_warmup,
)
from vllm.model_executor.warmup.kimi_k3_triton_warmup import (
    kimi_k3_triton_warmup,
)
from vllm.model_executor.warmup.qwen4_exp_qsa_warmup import (
    qwen4_exp_qsa_triton_warmup,
)
from vllm.model_executor.warmup.qwen_triton_warmup import qwen_triton_warmup
from vllm.model_executor.warmup.qwen_vl_triton_warmup import qwen_vl_triton_warmup
from vllm.model_executor.warmup.replayssm_warmup import (
    replayssm_autotune_warmup,
    replayssm_lifecycle_warmup,
)
from vllm.model_executor.warmup.watermark_sample_warmup import (
    watermark_sample_warmup,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_supported
from vllm.utils.flashinfer import has_flashinfer

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_LL_BF16_WARMUP_M_RANGE = range(1, 17)


@contextmanager
def _outside_kv_cache_transient_window(worker: "Worker") -> Iterator[None]:
    """Keep a one-off tuning step out of the extensible KV cache's reserve.

    An extensible KV cache keeps free the allocator peak its warmup steps reach
    (`reserved_headroom_bytes`). Autotuning profiles every candidate tactic
    over all token buckets on scratch buffers that serving never allocates
    again, so its peak is not a serving transient. Record the transient reached
    before tuning, then restart peak tracking afterwards; the warmup steps that
    follow run with the tuned tactics and measure their own transients.
    """
    kv_cache = worker.model_runner.extensible_kv_cache
    if kv_cache is None:
        yield
        return
    kv_cache.record_transient_peak()
    try:
        yield
    finally:
        gc.collect()
        torch.accelerator.synchronize()
        torch.accelerator.reset_peak_memory_stats(worker.device)


def _warmup_flashinfer_attention(worker: "Worker") -> None:
    from vllm.distributed.parallel_state import get_pp_group

    # Only warmup if the model has FlashInfer attention groups
    # and is not a pooling model
    def _is_flashinfer_backend(backend):
        try:
            return backend.get_name() == "FLASHINFER"
        except NotImplementedError:
            return False

    local_flashinfer_warmup = (
        not worker.model_runner.is_pooling_model
        and bool(worker.model_runner.attn_groups)
        and any(
            _is_flashinfer_backend(group.backend)
            for groups in worker.model_runner.attn_groups
            for group in groups
        )
    )
    # The mixed warmup uses worker.execute_model, which participates in PP
    # send/recv operations. Every PP rank must make the same warmup decision.
    pp_group = get_pp_group()
    eligible_pp_ranks = int(local_flashinfer_warmup)
    if pp_group.world_size > 1:
        eligibility = torch.tensor([eligible_pp_ranks], dtype=torch.int32, device="cpu")
        pp_group.cpu_all_reduce_(eligibility)
        eligible_pp_ranks = int(eligibility.item())

    if eligible_pp_ranks > 0:
        logger.info_once("Warming up FlashInfer attention.")
        mixed_batch_attention_warmup(worker)


def _ll_bf16_router_shapes_from_model(
    model: torch.nn.Module,
) -> tuple[tuple[int, int], ...]:
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    shapes: set[tuple[int, int]] = set()
    for module in model.modules():
        if not isinstance(module, GateLinear):
            continue
        weight = getattr(module, "weight", None)
        if not isinstance(weight, torch.Tensor):
            continue
        if weight.dim() != 2 or weight.dtype != torch.bfloat16:
            continue
        n, k = weight.shape
        if k % 8 == 0:
            shapes.add((int(k), int(n)))
    return tuple(sorted(shapes))


def _warmup_ll_bf16_router_gemm(model: torch.nn.Module) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
        is_available as is_ll_bf16_gemm_available,
    )
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
        ll_bf16_gemm_kernel,
    )

    if not is_ll_bf16_gemm_available():
        return

    shapes = _ll_bf16_router_shapes_from_model(model)
    if not shapes:
        logger.debug_once(
            "Skipping ll_bf16 router GEMM warmup: no bf16 GateLinear shapes found."
        )
        return

    logger.info_once("Warming up ll_bf16 router GEMM kernels for shapes: %s.", shapes)
    ll_bf16_gemm_kernel.warmup(
        shapes=shapes,
        m_values=_LL_BF16_WARMUP_M_RANGE,
    )


def _warmup_skinny_gemm(model: torch.nn.Module) -> None:
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
        SkinnyGemmConfig,
        shape_dynamic_skinny_gemm,
    )
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm_plans import (
        get_skinny_gemm_plan,
    )

    configs: set[SkinnyGemmConfig] = set()
    for module in model.modules():
        if not getattr(module, "use_skinny_gemm", False):
            continue
        plan = get_skinny_gemm_plan(*module.weight.shape)
        if plan is not None:
            configs.update(plan.values())
    if configs:
        # Compiled by cutedsl_warmup() below.
        shape_dynamic_skinny_gemm.request_warmup_configs(torch.bfloat16, configs)


def _warmup_bf16x3_router_gemm(
    model: torch.nn.Module,
    max_num_tokens: int,
) -> None:
    from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_sm100 import (  # noqa: E501
        warmup_bf16x3_router_gemm,
    )
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    gate = next(
        (
            module
            for module in model.modules()
            if isinstance(module, GateLinear) and module.allow_bf16x3_router_gemm
        ),
        None,
    )
    if gate is None:
        logger.debug_once(
            "Skipping BF16x3 router GEMM warmup: no eligible GateLinear found."
        )
        return

    min_num_tokens = gate.FP32_MAX_TOKENS + 1 if gate.allow_fp32_router_gemm else 1
    logger.info_once(
        "Warming up BF16x3 router GEMM for K=%d, M=%d.",
        gate.input_size,
        gate.output_size,
    )
    configs = warmup_bf16x3_router_gemm(
        gate.input_size,
        gate.output_size,
        min_num_tokens,
        max_num_tokens,
    )
    logger.info_once("Warmed up BF16x3 router GEMM configs: %s.", configs)


def _warmup_gemm_rs_ar() -> None:
    # Model construction (Kimi-K3, DeepSeek-V4.1) imports this module only
    # when GEMM-RS/AR is enabled and initializes its singleton before
    # kernel_warmup runs. Avoid importing it here so other models do not
    # compile the RS/AR variants.
    module = sys.modules.get("vllm.model_executor.kernels.linear.cute_dsl.gemm_rs_ar")
    if module is None:
        return
    compiled = module.warmup_gemm_rs_ar()
    if compiled:
        logger.info_once("Warmed up %d GEMM-RS/AR variants.", compiled)


def _autotune_kimi_k3_kda_qkvg(model: torch.nn.Module) -> None:
    module = sys.modules.get("vllm.models.kimi_k3.nvidia.low_latency_gemm")
    if module is not None:
        module.autotune_kda_qkvg(model)


def _aiter_gemm_m_buckets(max_m: int) -> list[int]:
    """One token count per AITER tuned-GEMM bucket up to ``max_m``.

    AITER pads M to 1, 2, 4 or 8 below 16, then to multiples of 16 / 32 / 64 /
    128 up to 256 / 1024 / 4096 / beyond, and builds each bucket's kernel on
    first use.
    """
    buckets = [m for m in (1, 2, 4, 8) if m <= max_m]
    for step, upper in ((16, 256), (32, 1024), (64, 4096), (128, max_m)):
        start = (buckets[-1] // step + 1) * step if buckets else step
        buckets.extend(range(start, min(upper, max_m) + 1, step))
    if max_m > 0 and buckets[-1] != max_m:
        buckets.append(max_m)
    return buckets


def _rocm_aiter_gemm_warmup(worker: "Worker") -> None:
    if not worker.vllm_config.kernel_config.enable_rocm_aiter_gemm_warmup:
        return
    max_m = worker.scheduler_config.max_num_batched_tokens
    # Other AITER tables key exact M at multiples of 8 up to 512; max_m - 1
    # covers Triton's divisibility specialization.
    sizes = sorted(
        {
            m
            for m in (
                *_aiter_gemm_m_buckets(max_m),
                *range(8, min(512, max_m) + 1, 8),
                max_m - 1,
            )
            if m > 0
        }
    )
    start = time.perf_counter()
    for num_tokens in sizes:
        worker.model_runner._dummy_run(num_tokens, skip_eplb=True)
    logger.info(
        "Warmed up AITER GEMMs at %d token counts in %.1fs.",
        len(sizes),
        time.perf_counter() - start,
    )


def _mistral_large5_sm120_prefill_warmup(worker: "Worker") -> None:
    """Pre-compile Triton kernels used by NemoChonk-Nano / ML5 SM120 prefill."""
    if not current_platform.is_device_capability_family(120):
        return
    if os.getenv("VLLM_SM120_PREFILL_WARMUP", "1") == "0":
        return
    model = worker.get_model()
    is_ml5 = any(
        type(m).__module__.startswith("vllm.models.mistral.mistral_large5")
        for m in model.modules()
    )
    if not is_ml5:
        return

    t0 = time.perf_counter()
    dev = worker.device
    logger.info("Warming up Mistral Large 5 SM120 prefill Triton kernels.")

    # Discover typical head dimensions from model modules with NemoChonk defaults.
    h_idx, d_idx = 4, 128
    h_q = 16
    h_gdp, hh_gdp, dk_gdp, dv_gdp = 24, 3, 128, 64
    for m in model.modules():
        if hasattr(m, "n_heads") and hasattr(m, "head_dim") and hasattr(m, "topk"):
            h_idx = int(m.n_heads)
            d_idx = int(m.head_dim)
        elif hasattr(m, "local_v_heads") and hasattr(m, "num_householder"):
            h_gdp = int(m.local_v_heads)
            hh_gdp = int(m.num_householder)
            dk_gdp = int(m.head_k_dim)
            dv_gdp = int(m.head_v_dim)
        elif hasattr(m, "num_heads") and getattr(m, "head_dim", None) == 256:
            h_q = int(m.num_heads)

    tmp: list[torch.Tensor] = []
    with torch.inference_mode():
        # 1. FP8 MQA indexer prefill logits (_fp8_mqa_logits_prefill_tiled_kernel)
        try:
            from vllm.utils.sm120_mqa_logits import triton_fp8_mqa_logits

            for k_len in (1, 17, 128, 129):
                k_fp8 = torch.zeros((k_len, d_idx), dtype=torch.float8_e4m3fn, device=dev)
                k_sf = torch.ones((k_len,), dtype=torch.float32, device=dev)
                ks = torch.zeros((64,), dtype=torch.int32, device=dev)
                ke = torch.full((64,), k_len, dtype=torch.int32, device=dev)
                for m_tok in (1, 4, 15, 17, 32):
                    q_fp8 = torch.zeros(
                        (m_tok, h_idx, d_idx), dtype=torch.float8_e4m3fn, device=dev
                    )
                    w = torch.ones((m_tok, h_idx), dtype=torch.float32, device=dev)
                    triton_fp8_mqa_logits(
                        (q_fp8, None), (k_fp8, k_sf), w, ks[:m_tok], ke[:m_tok], k_len
                    )
                    del q_fp8, w
                del k_fp8, k_sf, ks, ke
        except Exception as exc:
            logger.warning("ML5 warmup (fp8_mqa_logits) skipped: %s", exc)

        # 2. Sparse MQA FP8 prefill kernels (s_q > 32 bypasses CUDA decode path)
        try:
            from vllm.models.mistral.mistral_large5.nvidia.sparse_mqa_triton import (
                FP8_ROW_BYTES,
                triton_sparse_mqa_fp8_fwd,
                triton_sparse_mqa_fp8_gather_bf16,
            )

            kv_len = 128
            kv_fp8 = torch.zeros((kv_len, 1, FP8_ROW_BYTES), dtype=torch.uint8, device=dev)
            rows = torch.arange(4, dtype=torch.int32, device=dev)
            triton_sparse_mqa_fp8_gather_bf16(kv_fp8, rows)
            tmp.extend([kv_fp8, rows])
            for s_q in (1, 2, 3, 4, 6, 8, 12, 16, 33, 64):
                q_bf16 = torch.zeros((s_q, h_q, 256), dtype=torch.bfloat16, device=dev)
                idx = torch.zeros((s_q, 1, 64), dtype=torch.int32, device=dev)
                tkl = torch.full((s_q,), 32, dtype=torch.int32, device=dev)
                for n_splits in (1, 2, 4, 8, 16):
                    triton_sparse_mqa_fp8_fwd(
                        q_bf16, kv_fp8, idx, 256**-0.5, num_splits=n_splits
                    )
                    triton_sparse_mqa_fp8_fwd(
                        q_bf16,
                        kv_fp8,
                        idx,
                        256**-0.5,
                        topk_length=tkl,
                        num_splits=n_splits,
                    )
                del q_bf16, idx, tkl
        except Exception as exc:
            logger.warning("ML5 warmup (sparse_mqa_fp8) skipped: %s", exc)

        # 3. FLA l2norm_fwd (l2norm_fwd_kernel2)
        try:
            from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

            for n_tok in (16, 17):
                x = torch.randn(
                    (1, n_tok, h_gdp, dk_gdp), dtype=torch.bfloat16, device=dev
                )
                l2norm_fwd(x)
                del x
        except Exception as exc:
            logger.warning("ML5 warmup (l2norm_fwd) skipped: %s", exc)

        # 4. BuildPrefillChunkMetadataKernel
        try:
            from vllm.v1.attention.backends.mla.indexer import (
                _BUILD_PREFILL_CHUNK_METADATA_KERNEL,
            )

            qsl = torch.tensor([0, 64], dtype=torch.int32, device=dev)
            ulen_a = torch.tensor([64], dtype=torch.int32, device=dev)
            ccl_a = torch.tensor([0, 64], dtype=torch.int32, device=dev)
            ulen_u = torch.tensor([0, 64], dtype=torch.int32, device=dev)[1:]
            ccl_u = torch.tensor([0, 0, 64], dtype=torch.int32, device=dev)[1:]
            t2s = torch.empty((64,), dtype=torch.int32, device=dev)
            cks = torch.empty((64,), dtype=torch.int32, device=dev)
            cke = torch.empty((64,), dtype=torch.int32, device=dev)
            tmp.extend([qsl, ulen_a, ccl_a, ulen_u, ccl_u, t2s, cks, cke])
            for qs_start, qs_stop in (
                (0, 1),
                (0, 17),
                (0, 64),
                (1, 17),
                (1, 64),
                (2, 17),
                (2, 64),
                (16, 33),
                (16, 64),
            ):
                for u_t in (ulen_a, ulen_u):
                    for c_t in (ccl_a, ccl_u):
                        _BUILD_PREFILL_CHUNK_METADATA_KERNEL(
                            qsl,
                            u_t,
                            c_t,
                            c_t,
                            t2s,
                            cks,
                            cke,
                            qs_start,
                            qs_stop,
                            0,
                            1,
                            1,
                            num_reqs=1,
                            COMPRESS_RATIO=1,
                        )
        except Exception as exc:
            logger.warning("ML5 warmup (BuildPrefillChunkMetadataKernel) skipped: %s", exc)

        # 5. _topk_log_softmax_kernel via compute_token_logprobs
        try:
            from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

            for l_dt in (torch.float32, torch.bfloat16):
                logits = torch.zeros((2, 4096), dtype=l_dt, device=dev)
                for k in (1, 2, 4, 5, 16):
                    tids = torch.zeros((2, k), dtype=torch.int64, device=dev)
                    compute_token_logprobs(logits, tids)
                    del tids
                del logits
        except Exception as exc:
            logger.warning("ML5 warmup (compute_token_logprobs) skipped: %s", exc)

        # 6. FLA gated_delta_net_prefill Triton kernels
        try:
            from vllm.models.mistral.mistral_large5.nvidia.gdp import (
                gated_delta_net_prefill,
            )

            for t_tok in (64, 17):
                q = torch.randn((t_tok, h_gdp, dk_gdp), dtype=torch.bfloat16, device=dev)
                k = torch.randn(
                    (t_tok, h_gdp, hh_gdp, dk_gdp), dtype=torch.bfloat16, device=dev
                )
                v = torch.randn(
                    (t_tok, h_gdp, hh_gdp, dv_gdp), dtype=torch.bfloat16, device=dev
                )
                g = torch.zeros((t_tok, h_gdp), dtype=torch.float32, device=dev)
                b = torch.full(
                    (t_tok, h_gdp, hh_gdp), 0.5, dtype=torch.float32, device=dev
                )
                s0 = torch.zeros(
                    (1, h_gdp, dv_gdp, dk_gdp), dtype=torch.float32, device=dev
                )
                cu = torch.tensor([0, t_tok], dtype=torch.int32, device=dev)
                gated_delta_net_prefill(q, k, v, g, b, s0, cu)
                del q, k, v, g, b, s0, cu
        except Exception as exc:
            logger.warning("ML5 warmup (gated_delta_net_prefill) skipped: %s", exc)

        # 7. Sampling + spec-decode rejection kernels (min_p, temperature,
        # FP32 gumbel, and masked/unmasked rejection_sample).
        try:
            from vllm.v1.worker.gpu.sample.gumbel import (
                apply_temperature,
                gumbel_sample,
            )
            from vllm.v1.worker.gpu.sample.min_p import (
                apply_draft_min_p_pre_temp,
                apply_min_p,
            )

            vocab_size = int(worker.model_runner.model_config.get_vocab_size())
            logits_f32 = torch.zeros((2, vocab_size), dtype=torch.float32, device=dev)
            exp_idx = torch.zeros((2,), dtype=torch.int32, device=dev)
            min_p_t = torch.tensor([0.005], dtype=torch.float32, device=dev)
            temp_t = torch.tensor([1.0], dtype=torch.float32, device=dev)
            seed_t = torch.tensor([0], dtype=torch.int64, device=dev)
            pos_t = torch.zeros((2,), dtype=torch.int64, device=dev)
            apply_min_p(logits_f32, exp_idx, min_p_t)
            logits_bf16 = torch.zeros((2, vocab_size), dtype=torch.bfloat16, device=dev)
            idx_i64 = torch.zeros((2,), dtype=torch.int64, device=dev)
            apply_draft_min_p_pre_temp(logits_bf16, idx_i64, temp_t, min_p_t)
            del logits_bf16, idx_i64
            apply_temperature(logits_f32, exp_idx, temp_t)
            gumbel_sample(
                logits_f32,
                exp_idx,
                temp_t,
                seed_t,
                pos_t,
                apply_temperature=False,
                is_drafting=False,
            )
            del logits_f32, exp_idx, min_p_t, temp_t, seed_t, pos_t

            rs = getattr(worker.model_runner, "rejection_sampler", None)
            spec = getattr(worker.model_runner, "speculator", None)
            if rs is not None and spec is not None:
                from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
                    rejection_sample,
                )

                num_spec = int(rs.num_speculative_steps)
                n_log = num_spec + 1
                t_logits = torch.zeros(
                    (n_log, vocab_size), dtype=torch.float32, device=dev
                )
                d_samp = torch.zeros((n_log,), dtype=torch.int64, device=dev)
                cu_log = torch.tensor([0, n_log], dtype=torch.int32, device=dev)
                pos_s = torch.arange(n_log, dtype=torch.int64, device=dev)
                idx_m = torch.zeros((1,), dtype=torch.int32, device=dev)
                exp_m = torch.zeros((n_log,), dtype=torch.int32, device=dev)
                exp_lp = torch.arange(n_log, dtype=torch.int32, device=dev)
                temp_s = torch.tensor([1.0], dtype=torch.float32, device=dev)
                seed_s = torch.tensor([0], dtype=torch.int64, device=dev)
                for skip_masked in (False, True):
                    rejection_sample(
                        t_logits,
                        None,
                        d_samp,
                        cu_log,
                        pos_s,
                        idx_m,
                        exp_m,
                        exp_lp,
                        temp_s,
                        seed_s,
                        num_spec,
                        use_fp64=rs.sampler.use_fp64_gumbel,
                        skip_masked_vocab_blocks=skip_masked,
                    )
                del (
                    t_logits,
                    d_samp,
                    cu_log,
                    pos_s,
                    idx_m,
                    exp_m,
                    exp_lp,
                    temp_s,
                    seed_s,
                )
        except Exception as exc:
            logger.warning("ML5 warmup (sampling/min_p/rejection) skipped: %s", exc)

    tmp.clear()
    torch.accelerator.synchronize()
    logger.info(
        "Mistral Large 5 SM120 prefill warmup finished in %.2fs.",
        time.perf_counter() - t0,
    )


def kernel_warmup(worker: "Worker", *, process_local_only: bool = False):
    from vllm.model_executor.warmup.step5_dsa_warmup import step5_dsa_warmup

    enable_jit_warmup = worker.vllm_config.kernel_config.enable_jit_warmup
    if enable_jit_warmup:
        logger.info("JIT kernel warmup starting.")
        jit_warmup_start = time.perf_counter()
        try:
            worker.model_runner.jit_warmup_registry.warmup()
        except Exception:
            logger.exception(
                "JIT kernel warmup failed after %.2fs.",
                time.perf_counter() - jit_warmup_start,
            )
            raise
        logger.info(
            "JIT kernel warmup finished in %.2fs.",
            time.perf_counter() - jit_warmup_start,
        )

    qwen_triton_warmup(worker.model_runner, worker.vllm_config.model_config)
    qwen_vl_triton_warmup(worker.model_runner)
    replayssm_lifecycle_warmup(worker.model_runner)
    _mistral_large5_sm120_prefill_warmup(worker)

    compilation_config = worker.vllm_config.compilation_config
    cudagraph_capture_sizes = list(compilation_config.cudagraph_capture_sizes or [])

    # Run next so input-prep kernels JIT against pristine runner state.
    if enable_jit_warmup:
        kimi_k3_triton_warmup(worker)
        watermark_sample_warmup(worker)
        qwen4_exp_qsa_triton_warmup(worker)

    if enable_jit_warmup and current_platform.is_device_capability_family(100):
        _warmup_bf16x3_router_gemm(
            worker.get_model(),
            worker.scheduler_config.max_num_batched_tokens,
        )

    if current_platform.has_device_capability(90):
        _warmup_ll_bf16_router_gemm(worker.get_model())

    _warmup_gemm_rs_ar()

    if worker.vllm_config.kernel_config.enable_cutedsl_warmup:
        # TODO(roberto): Remove after registered CuTeDSL warmups are migrated
        # to the shared JIT warmup infrastructure.
        # https://github.com/vllm-project/vllm/pull/47451
        _warmup_skinny_gemm(worker.get_model())
        cutedsl_warmup()

    if process_local_only:
        return

    if current_platform.is_rocm():
        from vllm.model_executor.warmup.rocm_segmented_attn_autotune_warmup import (
            rocm_segmented_attn_autotune_warmup,
        )

        rocm_segmented_attn_autotune_warmup(worker)
        _rocm_aiter_gemm_warmup(worker)

    flashinfer_sparse_mla_decode_autotune_warmup(worker)
    deepseek_v4_sparse_mla_attention_warmup(worker)
    step5_dsa_warmup(worker)

    # Deep GEMM warmup
    do_deep_gemm_warmup = (
        is_deep_gemm_supported() and envs.VLLM_DEEP_GEMM_WARMUP != "skip"
    )
    if do_deep_gemm_warmup:
        model = worker.get_model()
        max_tokens = worker.scheduler_config.max_num_batched_tokens
        deep_gemm_warmup(model, max_tokens)

    b12x_warmup(worker, cudagraph_capture_sizes)

    if current_platform.is_cuda():
        # The MSA kernels, and the CuTe DSL their modules import, are CUDA-only.
        # Platforms without the `cutlass` package (Windows) skip them instead of
        # failing engine startup with an ImportError.
        try:
            from vllm.model_executor.warmup.minimax_m3_msa_warmup import (
                minimax_m3_msa_warmup,
            )
        except ImportError as exc:
            logger.debug("Skipping MiniMax M3 MSA warmup: %s", exc)
        else:
            minimax_m3_msa_warmup(worker)

    # Allocate the exact decode-sized workspace, autotune cache misses, and
    # resolve every CUDA Graph bucket before capture begins.
    # Lazy import: flashinfer_pcie_ipc_all_reduce imports flashinfer.comm,
    # which initializes CUDA at import time and must not run at module scope.
    if envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:
        from vllm.distributed.device_communicators import (
            flashinfer_pcie_ipc_all_reduce,
        )

        flashinfer_pcie_ipc_all_reduce.warmup_flashinfer_pcie_ipc_allreduce(worker)

    enable_flashinfer_autotune = (
        worker.vllm_config.kernel_config.enable_flashinfer_autotune
    )
    # FlashInfer autotune for Hopper (SM 9.0) and Blackwell (SM 10.0) GPUs
    if enable_flashinfer_autotune is False:
        logger.info_once("Skipping FlashInfer autotune because it is disabled.")
    elif has_flashinfer() and current_platform.has_device_capability(90):
        with _outside_kv_cache_transient_window(worker):
            flashinfer_autotune(worker.model_runner)

    _warmup_flashinfer_attention(worker)


def _flashinfer_autotune_skip_ops(runner: "GPUModelRunner") -> set[str] | None:
    if envs.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS is not None:
        return set(envs.VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS) or None

    from vllm.model_executor.kernels.linear import (
        FlashInferCuteDslNvFp4LinearKernel,
    )

    skip_ops: set[str] = set()
    if runner.cache_config.enable_extensible_kv_cache:
        # The trtllm-gen MLA decode sweep reads arbitrary block ids, which
        # an extensible KV cache has not committed yet.
        skip_ops.add("trtllm_batch_decode_mla")
    for module in runner.get_model().modules():
        for holder_name in ("quant_method", "scheme"):
            kernel = getattr(getattr(module, holder_name, None), "kernel", None)
            # CuTe-DSL mm_fp4 tuning JIT-compiles every tactic and its
            # fallback is already the heuristic; all mm_fp4 backends share
            # the "fp4_gemm" op name, so skip only when cute-dsl is selected.
            if isinstance(kernel, FlashInferCuteDslNvFp4LinearKernel):
                skip_ops.add("fp4_gemm")
    return skip_ops or None


def _flashinfer_deferred_moe_token_counts(
    runner: "GPUModelRunner",
) -> tuple[int, ...]:
    """Return bounded token counts that exercise deferred MoE finalization."""
    from vllm.model_executor.layers.fused_moe import MoERunner

    max_tokens = runner.scheduler_config.max_num_batched_tokens
    token_counts: list[int] = []
    for module in runner.get_model().modules():
        if not isinstance(module, MoERunner):
            continue

        moe_config = module.moe_config
        max_deferred_tokens = moe_config.defer_moe_finalize_max_num_tokens
        if moe_config.use_deferred_moe_finalize and max_deferred_tokens > 0:
            token_counts.append(min(max_tokens, max_deferred_tokens))

    return tuple(dict.fromkeys(token_counts))


def _flashinfer_autotune_token_counts(runner: "GPUModelRunner") -> tuple[int, ...]:
    max_tokens = runner.scheduler_config.max_num_batched_tokens
    # Tune the widest bucket set first so bounded passes reuse its configs.
    token_counts = [max_tokens]
    token_counts.extend(_flashinfer_deferred_moe_token_counts(runner))
    return tuple(dict.fromkeys(token_counts))


def _run_flashinfer_autotune_dummy_runs(
    runner: "GPUModelRunner", *, skip_attn: bool = False
) -> None:
    import vllm.utils.flashinfer as fi_utils
    from vllm.models.deepseek_v41.attention import autotune_indexer_wq_b

    dummy_run_kwargs = {"skip_attn": True} if skip_attn else {}
    for num_tokens in _flashinfer_autotune_token_counts(runner):
        # The drafter may use more tokens than this pass in the same dummy run.
        # Include its max M when building the autotune buckets.
        max_tuning_tokens = num_tokens
        speculator = runner.speculator
        if speculator is not None:
            num_query_per_req = speculator.num_query_per_req
            num_draft_reqs = min(
                num_tokens,
                runner.max_num_reqs,
                runner.max_num_tokens // num_query_per_req,
            )
            max_tuning_tokens = max(
                max_tuning_tokens, num_draft_reqs * num_query_per_req
            )

        tuning_buckets = fi_utils.flashinfer_get_hybrid_num_tokens_buckets(
            max_tuning_tokens
        )
        logger.info(
            "Running FlashInfer autotune with %d tokens and token buckets %s.",
            num_tokens,
            tuning_buckets,
        )
        # Round M up to match serving-time bucket selection for non-bucket M.
        # See https://github.com/flashinfer-ai/flashinfer/issues/5450
        with fi_utils.autotune(tuning_buckets=tuning_buckets, round_up=True):
            runner._dummy_run(
                num_tokens=num_tokens,
                skip_eplb=True,
                is_profile=True,
                randomize_inputs=True,
                **dummy_run_kwargs,
            )
            autotune_indexer_wq_b(runner.get_model(), max_tuning_tokens)


def _autotune_cache_fingerprint(path: Path) -> tuple[str, int] | None:
    """Identify a saved autotune file by its FlashInfer metadata and size."""
    try:
        configs = json.loads(path.read_text())
        metadata = configs.pop("_metadata", None)
    except (OSError, ValueError, AttributeError):
        return None
    return json.dumps(metadata, sort_keys=True), len(configs)


def _all_ranks_have_matching_cache(path: Path, group) -> bool:
    """True iff every rank in ``group`` has its own, mutually consistent file."""
    fingerprint = _autotune_cache_fingerprint(path)
    if group.world_size == 1:
        return fingerprint is not None
    gathered: list[tuple[str, int] | None] = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, fingerprint, group=group.cpu_group)
    return fingerprint is not None and all(f == fingerprint for f in gathered)


def _load_shared_autotune_cache(cache_path: Path, tuner, tune_group) -> bool:
    """Load the per-rank autotune cache into the tuner, group-wide.

    Returns True only when every rank of the tune group had a matching file
    and loaded it: the dummy-run sweep contains collectives, so skipping it
    is safe only if the decision is unanimous.
    """
    if not _all_ranks_have_matching_cache(cache_path, tune_group):
        return False
    loaded = tuner.load_configs(str(cache_path))
    if tune_group.world_size > 1:
        loaded_by_rank: list[bool | None] = [None] * tune_group.world_size
        torch.distributed.all_gather_object(
            loaded_by_rank, loaded, group=tune_group.cpu_group
        )
        loaded = all(loaded_by_rank)
    if not loaded:
        tuner.clear_cache()
    return loaded


def flashinfer_autotune(runner: "GPUModelRunner", *, skip_attn: bool = False) -> None:
    """Autotune FlashInfer operations.
    FlashInfer have many implementations for the same operation,
    autotuning runs benchmarks for each implementation and stores
    the results. The results are cached transparently and
    future calls to FlashInfer will use the best implementation.
    Without autotuning, FlashInfer will rely on heuristics, which may
    be significantly slower.

    Args:
        runner: The model runner to tune.
        skip_attn: Additionally skip attention in the tuning dummy runs.

    With PP > 1, stages run different layers and may profile different ops,
    so each stage's TP group tunes separately with its own cache file;
    otherwise the world group tunes together. Per-tactic timings are
    averaged over the tuning group so all its ranks select the same tactic.

    Legacy results are persisted per rank: FlashInfer keys MoE entries by tp/ep rank
    (``MoERunner.get_cache_key_extras``), so one rank's file only hits on that
    rank. A rank with a cache hit skips the per-tactic reduce the others block
    in, so ranks keep loaded configs only if every rank in the tuning group
    has a matching file and successfully loads it.

    """
    from flashinfer.autotuner import AutoTuner, set_autotune_process_group

    import vllm.utils.flashinfer as fi_utils
    from vllm.distributed.parallel_state import (
        get_pp_group,
        get_tp_group,
        get_world_group,
    )

    world = get_world_group()
    pp_size = get_pp_group().world_size
    tune_group = get_tp_group() if pp_size > 1 else world
    is_leader = tune_group.rank_in_group == 0
    tuner = AutoTuner.get()

    autotune_kwargs: dict = {}
    skip_ops = _flashinfer_autotune_skip_ops(runner)
    if skip_ops:
        logger.info_once(
            "Skipping FlashInfer autotuning for ops %s",
            tuple(sorted(skip_ops)),
        )
        autotune_kwargs["skip_ops"] = skip_ops

    use_autotune_v2 = use_flashinfer_autotune_v2(runner)
    cache_hit = False
    if use_autotune_v2:
        from flashinfer import autotune_v2, autotune_v2_reload

        cache_root = resolve_flashinfer_autotune_v2_root()
        if is_leader:
            logger.info_once(
                "Using FlashInfer managed autotune cache (root=%s). Pass "
                "--disable-flashinfer-autotune to skip autotuning.",
                cache_root if cache_root is not None else "flashinfer default",
            )
        autotune_context = autotune_v2(
            mode="tune", cache_root=cache_root, **autotune_kwargs
        )
    else:
        cache_path = resolve_rank_flashinfer_autotune_file(runner)
        if is_leader:
            logger.info_once(
                "Using FlashInfer autotune cache file: %s. Pass "
                "--disable-flashinfer-autotune to skip autotuning.",
                cache_path,
            )

        cache_hit = _load_shared_autotune_cache(cache_path, tuner, tune_group)
        autotune_context = fi_utils.autotune(tune_mode=True, **autotune_kwargs)

    group = tune_group.cpu_group if tune_group.world_size > 1 else None
    set_autotune_process_group(group)
    try:
        with torch.inference_mode(), autotune_context:
            hisparse_enabled = (
                runner.vllm_config.attention_config.hisparse_config is not None
            )
            skip_attn = skip_attn or hisparse_enabled
            if hisparse_enabled:
                # HiSparse hot-buffer attention is bounded by decode batch
                # size, not the prefill-sized batch used for the full model.
                autotune_hisparse_flashinfer_attention(runner)
            if not cache_hit:
                _run_flashinfer_autotune_dummy_runs(runner, skip_attn=skip_attn)
            replayssm_autotune_warmup(runner)
            _autotune_kimi_k3_kda_qkvg(runner.get_model())
    finally:
        set_autotune_process_group(None)

    if world.world_size > 1:
        world.barrier()
    if use_autotune_v2:
        if world.world_size > 1:
            # All ranks serve the shared store's final state after publishing.
            autotune_v2_reload()
            world.barrier()
    elif tuner._dirty:
        tuner.save_configs(str(cache_path))
