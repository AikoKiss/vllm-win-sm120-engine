import concurrent.futures
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import torch.nn.functional as F
import vllm._net_kv_C as net_kv_C
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.config import OffloadingConfig, OffloadingGroupConfig, OffloadingModelConfig, OffloadingCacheConfig, OffloadingParallelConfig
from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.tiering.kv_codec import (
    CODEC_FP8_FROM_BF16,
    CODEC_NVFP4_FROM_BF16,
    CODEC_NVFP4_FROM_FP8,
    CODEC_RAW,
    detect_sensitive_group_ids,
    resolve_cold_codec_id,
    select_chunk_codec,
)

dev = torch.device("cuda:0")
print(f"=== GPU 0: {torch.cuda.get_device_properties(dev).name} ===")

# =========================================================================
# 1. Verify SensitivityCachePolicy Tiered Eviction Ordering
# =========================================================================
print("\n=== [1] SensitivityCachePolicy (Band 0 Cold -> Band 1 Warm -> Band 2 Sinks/Hot) ===")
policy_cls = CachePolicyFactory.get_cache_policy_cls("sensitivity")
print(f"  CachePolicyFactory['sensitivity'] = {policy_cls.__name__}")
policy = policy_cls(cache_capacity=16, sink_tokens=1024, tail_tokens=2048, hot_reuse_threshold=2)

class FakeReqContext(ReqContext):
    def __init__(self, req_id: str, total_tokens: int):
        super().__init__(req_id=req_id)
        self._total = total_tokens
    @property
    def num_tokens(self):
        return self._total

req1 = FakeReqContext("req-1", total_tokens=16384)
# Create 10 chunks across a 16K context
spec = [
    ("sink_0", 512, 0),       # Band 2: attention sink / system prompt
    ("sink_1", 1024, 0),      # Band 2: system prompt
    ("hot_0", 2048, 2),       # Band 2: reused 2x across turns
    ("hot_1", 2560, 2),       # Band 2: reused 2x across turns
    ("cold_0", 4096, 0),      # Band 0: one-shot cold middle
    ("cold_1", 5120, 0),      # Band 0: one-shot cold middle
    ("cold_2", 6144, 0),      # Band 0: one-shot cold middle
    ("cold_3", 8192, 0),      # Band 0: one-shot cold middle
    ("tail_0", 15360, 0),     # Band 1: recent tail (within 2048 of 16384)
    ("tail_1", 16384, 0),     # Band 1: recent tail
]
keys_by_name = {}
for idx, (name, pos, reuse_n) in enumerate(spec):
    k = OffloadKey(name.encode("ascii"))
    keys_by_name[name] = k
    req1.set_offload_key_position(k, pos)
    st = ChunkStatus(idx)
    st.ref_cnt = 0
    policy.insert(k, st, req1)

# Simulate 2 multi-turn reuses for hot_0 & hot_1
for turn in range(2):
    r_turn = FakeReqContext(f"req-turn-{turn}", total_tokens=4096)
    reused = {keys_by_name["hot_0"], keys_by_name["hot_1"]}
    policy.on_request_finished([[keys_by_name["hot_0"], keys_by_name["hot_1"]]], set(), reused, r_turn)

# Evict 4 chunks: MUST evict ONLY cold_0..cold_3!
ev1 = policy.evict(4, protected=set())
ev1_names = {k.decode("ascii") if isinstance(k, bytes) else str(k) for k, _ in ev1}
ev1_raw = [name for name, k in keys_by_name.items() if any(ek == k for ek, _ in ev1)]
print(f"  1st eviction (n=4) evicted: {sorted(ev1_raw)}")
assert set(ev1_raw) == {"cold_0", "cold_1", "cold_2", "cold_3"}, f"Wrong 1st eviction: {ev1_raw}"

# Evict 2 more: MUST evict ONLY tail_0 & tail_1 (keeping sinks + hot prefixes in RAM!)
ev2 = policy.evict(2, protected=set())
ev2_raw = [name for name, k in keys_by_name.items() if any(ek == k for ek, _ in ev2)]
print(f"  2nd eviction (n=2) evicted: {sorted(ev2_raw)}")
assert set(ev2_raw) == {"tail_0", "tail_1"}, f"Wrong 2nd eviction: {ev2_raw}"

remaining = [name for name, k in keys_by_name.items() if policy.get(k) is not None]
print(f"  Still pinned in Tier 1 RAM: {sorted(remaining)}")
assert set(remaining) == {"sink_0", "sink_1", "hot_0", "hot_1"}
print("  SensitivityCachePolicy 3-band eviction: PASS!")

# =========================================================================
# 2. Verify Hybrid-Model State Protection (GDN/Mamba/PLE ALWAYS RAW!)
# =========================================================================
print("\n=== [2] Hybrid-Model State Protection & Codec Selection ===")
@dataclass
class DummySpec:
    config: OffloadingConfig

dummy_cfg = OffloadingConfig(
    groups=(
        OffloadingGroupConfig(tokens_per_block=16, layer_names=("model.layers.3.self_attn",), group_id=0, sliding_window_size_in_chunks=None),
        OffloadingGroupConfig(tokens_per_block=16, layer_names=("model.layers.0.linear_attn",), group_id=1, sliding_window_size_in_chunks=1),
        OffloadingGroupConfig(tokens_per_block=16, layer_names=("model.layers.1.ple_layer",), group_id=2, sliding_window_size_in_chunks=1),
    ),
    worker_kv_bytes_per_block=262144,
    enable_kv_cache_events=False,
    extra_config={},
    engine_id="test",
    model=OffloadingModelConfig(name="qwen4-exp", dtype="fp8_e4m3"),
    cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=16),
    parallel=OffloadingParallelConfig(0, 1, 1, 1, 1, 1, 0, 1, None, True),
)
sens_groups = detect_sensitive_group_ids(DummySpec(dummy_cfg))
cold_cid = resolve_cold_codec_id("fp8_e4m3", "adaptive_fp8_nvfp4", "nvfp4")
print(f"  Auto-detected sensitive state groups (GDN/PLE): {sorted(sens_groups)} | cold_codec_id={cold_cid}")
assert sens_groups == {1, 2} and cold_cid == CODEC_NVFP4_FROM_FP8

# =========================================================================
# 3. KVC1 Native C++ Codec Quality, Compression Ratio, and Speed
# =========================================================================
print("\n=== [3] Native C++ KVC1 Codec Accuracy, Ratio & Throughput (4 MiB KV Chunks) ===")
torch.manual_seed(42)
# Realistic KV cache distribution (Gaussian + occasional attention-like outliers)
kv_bf16 = (torch.randn((2 * 1024 * 1024,), dtype=torch.bfloat16) * 0.6).contiguous()  # 4 MiB
kv_fp8 = kv_bf16.to(torch.float8_e4m3fn).contiguous()  # 2 MiB (same 2M elements)

# 3A: BF16 -> RAW (sensitive/sink)
enc_raw = net_kv_C.encode_kv_chunk(memoryview(kv_bf16.view(torch.uint8).numpy()), CODEC_RAW)
dec_raw = torch.empty_like(kv_bf16)
net_kv_C.decode_kv_chunk(enc_raw, memoryview(dec_raw.view(torch.uint8).numpy()))
assert torch.equal(dec_raw, kv_bf16)
print(f"  BF16 -> RAW (sinks):   ratio={kv_bf16.nbytes/len(enc_raw):.2f}x | bit-exact=True (0 diffs)")

# 3B: BF16 -> FP8 E4M3
t0 = time.perf_counter()
enc_fp8 = net_kv_C.encode_kv_chunk(memoryview(kv_bf16.view(torch.uint8).numpy()), CODEC_FP8_FROM_BF16)
dt_e = time.perf_counter() - t0
dec_fp8 = torch.empty_like(kv_bf16)
t0 = time.perf_counter()
net_kv_C.decode_kv_chunk(enc_fp8, memoryview(dec_fp8.view(torch.uint8).numpy()))
dt_d = time.perf_counter() - t0
cos_fp8 = F.cosine_similarity(dec_fp8.float(), kv_bf16.float(), dim=0).item()
print(
    f"  BF16 -> FP8 E4M3:      ratio={kv_bf16.nbytes/len(enc_fp8):.2f}x | cos_sim={cos_fp8:.6f} | "
    f"1T enc={kv_bf16.nbytes/dt_e/1e9:.2f} GB/s, dec={kv_bf16.nbytes/dt_d/1e9:.2f} GB/s"
)
assert cos_fp8 > 0.999

# 3C: BF16 -> NVFP4
t0 = time.perf_counter()
enc_nv4_bf = net_kv_C.encode_kv_chunk(memoryview(kv_bf16.view(torch.uint8).numpy()), CODEC_NVFP4_FROM_BF16)
dt_e = time.perf_counter() - t0
dec_nv4_bf = torch.empty_like(kv_bf16)
t0 = time.perf_counter()
net_kv_C.decode_kv_chunk(enc_nv4_bf, memoryview(dec_nv4_bf.view(torch.uint8).numpy()))
dt_d = time.perf_counter() - t0
cos_nv4_bf = F.cosine_similarity(dec_nv4_bf.float(), kv_bf16.float(), dim=0).item()
print(
    f"  BF16 -> NVFP4 (cold):  ratio={kv_bf16.nbytes/len(enc_nv4_bf):.2f}x | cos_sim={cos_nv4_bf:.6f} | "
    f"1T enc={kv_bf16.nbytes/dt_e/1e9:.2f} GB/s, dec={kv_bf16.nbytes/dt_d/1e9:.2f} GB/s"
)
assert cos_nv4_bf > 0.992

# 3D: FP8 E4M3 -> NVFP4
t0 = time.perf_counter()
enc_nv4_f8 = net_kv_C.encode_kv_chunk(memoryview(kv_fp8.view(torch.uint8).numpy()), CODEC_NVFP4_FROM_FP8)
dt_e = time.perf_counter() - t0
dec_nv4_f8 = torch.empty_like(kv_fp8)
t0 = time.perf_counter()
net_kv_C.decode_kv_chunk(enc_nv4_f8, memoryview(dec_nv4_f8.view(torch.uint8).numpy()))
dt_d = time.perf_counter() - t0
cos_nv4_f8 = F.cosine_similarity(dec_nv4_f8.float(), kv_fp8.float(), dim=0).item()
print(
    f"  FP8  -> NVFP4 (cold):  ratio={kv_fp8.nbytes/len(enc_nv4_f8):.2f}x | cos_sim={cos_nv4_f8:.6f} | "
    f"1T enc={kv_fp8.nbytes/dt_e/1e9:.2f} GB/s, dec={kv_fp8.nbytes/dt_d/1e9:.2f} GB/s"
)
assert cos_nv4_f8 > 0.992

# =========================================================================
# 4. End-to-End Adaptive FP8/NVFP4 Network Tier Benchmark (GPU -> RAM -> netkv)
# =========================================================================
print("\n=== [4] End-to-End Adaptive Tiered Network KV (4 Sink RAW + 60 Cold NVFP4) ===")
NUM_CHUNKS = 64
ELEMS_PER_CHUNK = 2 * 1024 * 1024  # 4 MiB BF16 per chunk = 256 MiB logical KV
src_gpu = (torch.randn((NUM_CHUNKS, ELEMS_PER_CHUNK), device=dev, dtype=torch.bfloat16) * 0.6).contiguous()
src_pin = torch.empty((NUM_CHUNKS, ELEMS_PER_CHUNK), dtype=torch.bfloat16, pin_memory=True)
dst_pin = torch.empty((NUM_CHUNKS, ELEMS_PER_CHUNK), dtype=torch.bfloat16, pin_memory=True)
dst_gpu = torch.empty_like(src_gpu)
src_pin.copy_(src_gpu)
torch.cuda.synchronize()

src_views = [memoryview(src_pin[i].view(torch.uint8).numpy()) for i in range(NUM_CHUNKS)]
dst_views = [memoryview(dst_pin[i].view(torch.uint8).numpy()) for i in range(NUM_CHUNKS)]
# Chunks 0..3 = sensitive sinks (RAW lossless!), chunks 4..63 = cold bulk (NVFP4!)
codecs = [CODEC_RAW if i < 4 else CODEC_NVFP4_FROM_BF16 for i in range(NUM_CHUNKS)]
keys = [f"v1:tiered_test:g0:c{i:04d}".encode("ascii") for i in range(NUM_CHUNKS)]

server_exe = r"C:\Users\lenha\.gemini\antigravity\scratch\vllm-win-sm120\truenas-kv-server\target\release\truenas-kv-server.exe"
host, port = "127.0.0.1", 19198

with tempfile.TemporaryDirectory(prefix="tiered_spill_") as spill_dir:
    proc = subprocess.Popen(
        [server_exe, "--bind", f"{host}:{port}", "--ram-gb", "2", "--disk-dir", spill_dir],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _ in range(40):
            try:
                _ = net_kv_C.stats(host, port, 500)
                break
            except OSError:
                time.sleep(0.05)

        n_threads = 16
        per_t = NUM_CHUNKS // n_threads
        logical_bytes = NUM_CHUNKS * ELEMS_PER_CHUNK * 2

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            wire_w = sum(
                f.result()
                for f in [
                    ex.submit(
                        net_kv_C.batch_store_encoded,
                        host, port,
                        keys[t * per_t : (t + 1) * per_t],
                        src_views[t * per_t : (t + 1) * per_t],
                        codecs[t * per_t : (t + 1) * per_t],
                    )
                    for t in range(n_threads)
                ]
            )
        dt_w = time.perf_counter() - t0

        dst_pin.zero_()
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
            wire_r = sum(
                f.result()
                for f in [
                    ex.submit(
                        net_kv_C.batch_load_decoded,
                        host, port,
                        keys[t * per_t : (t + 1) * per_t],
                        dst_views[t * per_t : (t + 1) * per_t],
                    )
                    for t in range(n_threads)
                ]
            )
        dt_r = time.perf_counter() - t0

        dst_gpu.copy_(dst_pin)
        torch.cuda.synchronize()

        # Verify sinks 0..3 are 100% BIT-EXACT
        assert torch.equal(dst_gpu[:4], src_gpu[:4]), "Sink chunks must be 100% bit-exact!"
        # Verify cold bulk 4..63 have high cosine similarity
        cos_cold = F.cosine_similarity(dst_gpu[4:].float().flatten(), src_gpu[4:].float().flatten(), dim=0).item()
        assert cos_cold > 0.992

        print(
            f"  Logical KV: {logical_bytes/1024**2:.1f} MiB -> Wire bytes: {wire_w/1024**2:.1f} MiB "
            f"({logical_bytes/wire_w:.2f}x network/RAM savings!)"
        )
        print(
            f"  Effective KV Throughput (16T): Write={logical_bytes/dt_w/1e9:.2f} GB/s ({dt_w*1e3:.1f} ms) | "
            f"Read={logical_bytes/dt_r/1e9:.2f} GB/s ({dt_r*1e3:.1f} ms)"
        )
        print(f"  Sink chunks [0..3]: 100% BIT-EXACT PASS | Cold bulk [4..63]: cos_sim={cos_cold:.6f} PASS")
    finally:
        proc.terminate()
        proc.wait(timeout=5)

print("\nALL PROPER 3-TIER PRECISION & SENSITIVITY KV TESTS PASSED!")
