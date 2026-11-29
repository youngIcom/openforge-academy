import {
  LAB_TRANSLATIONS_ID,
  QUIZ_TRANSLATIONS_ID,
  SANDBOX_TRANSLATION_ID,
} from './interactiveLabsId'

export interface PythonLab {
  id: string
  title: string
  prompt: string
  hint: string
  starterCode: string
  solutionCode: string
  testCode: string
  isSandbox?: boolean
}

export interface QuizQuestion {
  id: string
  question: string
  options: string[]
  correctIndex: number
  explanation: string
}

function makeTestHarness(casesCode: string): string {
  return `
def _run_case(name, fn):
    try:
        fn()
        __test_results__.append({"name": name, "passed": True})
    except Exception as exc:
        __test_results__.append({"name": name, "passed": False, "error": str(exc) or type(exc).__name__})

${casesCode}
`
}

export const CURATED_LABS: Record<string, PythonLab> = {
  'insights-when-to-upgrade-gpus': {
    id: 'gpu-upgrade-economics',
    title: 'GPU Upgrade Cost-per-Token Lab',
    prompt:
      'Implement `cost_per_million_tokens(hourly_rate_usd, tokens_per_sec)` and `is_upgrade_worth_it(old_rate, old_tps, new_rate, new_tps)` to compare GPU generations by $/1M tokens.',
    hint: 'There are 3600 seconds in an hour. $/1M tokens = (hourly_rate_usd / (tokens_per_sec * 3600)) * 1_000_000.',
    starterCode: `def cost_per_million_tokens(hourly_rate_usd: float, tokens_per_sec: float) -> float:
    # TODO: Return the dollar cost per 1,000,000 generated/processed tokens
    pass

def is_upgrade_worth_it(old_rate: float, old_tps: float, new_rate: float, new_tps: float) -> bool:
    # TODO: Return True if the new GPU lowers cost per million tokens
    pass

print("H200 $/1M:", cost_per_million_tokens(3.50, 12000))
print("B200 $/1M:", cost_per_million_tokens(5.00, 24000))
`,
    solutionCode: `def cost_per_million_tokens(hourly_rate_usd: float, tokens_per_sec: float) -> float:
    tokens_per_hour = tokens_per_sec * 3600.0
    return (hourly_rate_usd / tokens_per_hour) * 1_000_000.0

def is_upgrade_worth_it(old_rate: float, old_tps: float, new_rate: float, new_tps: float) -> bool:
    return cost_per_million_tokens(new_rate, new_tps) < cost_per_million_tokens(old_rate, old_tps)
`,
    testCode: makeTestHarness(`
def _t1():
    val = cost_per_million_tokens(3.6, 1000.0)
    assert abs(val - 1.0) < 1e-6, f"Expected 1.0, got {val}"
_run_case("cost_per_million_tokens exact math", _t1)

def _t2():
    assert is_upgrade_worth_it(3.5, 12000, 5.0, 24000) is True, "2x throughput for 1.43x price should be worth it"
_run_case("upgrade worth it when speedup > price ratio", _t2)

def _t3():
    assert is_upgrade_worth_it(3.5, 12000, 8.0, 24000) is False, "2x throughput for 2.28x price should NOT be worth it"
_run_case("upgrade rejected when price ratio > speedup", _t3)
`),
  },

  'compute-accelerator': {
    id: 'roofline-classifier',
    title: 'Roofline Arithmetic Intensity Lab',
    prompt:
      'Implement `arithmetic_intensity(flops, bytes_moved)` (FLOPs/byte) and `classify_op(flops, bytes_moved, ridge_point=200.0)` returning `"memory-bound"` if intensity < ridge_point else `"compute-bound"`.',
    hint: 'Arithmetic intensity = flops / bytes_moved. Compare strictly against ridge_point.',
    starterCode: `def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    # TODO: Compute FLOPs per byte moved
    pass

def classify_op(flops: float, bytes_moved: float, ridge_point: float = 200.0) -> str:
    # TODO: Return "memory-bound" or "compute-bound"
    pass

print("GEMM:", classify_op(2e12, 1e9, 200.0))
print("LayerNorm:", classify_op(5e8, 1e9, 200.0))
`,
    solutionCode: `def arithmetic_intensity(flops: float, bytes_moved: float) -> float:
    return flops / bytes_moved

def classify_op(flops: float, bytes_moved: float, ridge_point: float = 200.0) -> str:
    return "memory-bound" if arithmetic_intensity(flops, bytes_moved) < ridge_point else "compute-bound"
`,
    testCode: makeTestHarness(`
def _t1():
    assert abs(arithmetic_intensity(2e12, 1e9) - 2000.0) < 1e-6
_run_case("arithmetic_intensity computes FLOPs/byte", _t1)

def _t2():
    assert classify_op(2e12, 1e9, 200.0) == "compute-bound"
_run_case("large GEMM classified compute-bound", _t2)

def _t3():
    assert classify_op(1e10, 1e9, 200.0) == "memory-bound"
_run_case("elementwise op classified memory-bound", _t3)
`),
  },

  storage: {
    id: 'checkpoint-io-estimator',
    title: 'Checkpoint Size & Storage Write-Time Lab',
    prompt:
      'Implement `checkpoint_size_gib(params_billions, bytes_per_param=16)` and `write_time_seconds(size_gib, bandwidth_gib_s)` to estimate checkpoint flush stalls.',
    hint: '1 billion = 1e9. 1 GiB = 1024**3 bytes. write_time_seconds = size_gib / bandwidth_gib_s.',
    starterCode: `def checkpoint_size_gib(params_billions: float, bytes_per_param: int = 16) -> float:
    # TODO: Convert total checkpoint bytes into GiB (1024**3)
    pass

def write_time_seconds(size_gib: float, bandwidth_gib_s: float) -> float:
    # TODO: Compute checkpoint write duration in seconds
    pass

sz = checkpoint_size_gib(70, bytes_per_param=16)
print(f"70B checkpoint: {sz:.1f} GiB -> {write_time_seconds(sz, 10.0):.1f}s @ 10 GiB/s")
`,
    solutionCode: `def checkpoint_size_gib(params_billions: float, bytes_per_param: int = 16) -> float:
    total_bytes = params_billions * 1e9 * bytes_per_param
    return total_bytes / (1024 ** 3)

def write_time_seconds(size_gib: float, bandwidth_gib_s: float) -> float:
    return size_gib / bandwidth_gib_s
`,
    testCode: makeTestHarness(`
def _t1():
    expected = (70 * 1e9 * 16) / (1024 ** 3)
    got = checkpoint_size_gib(70, 16)
    assert abs(got - expected) < 1e-4, f"Expected {expected}, got {got}"
_run_case("70B checkpoint size in GiB", _t1)

def _t2():
    got = write_time_seconds(500.0, 25.0)
    assert abs(got - 20.0) < 1e-6, f"Expected 20.0s, got {got}"
_run_case("write_time_seconds calculation", _t2)
`),
  },

  'network-comms': {
    id: 'ring-allreduce-volume',
    title: 'Ring AllReduce Communication Volume Lab',
    prompt:
      'Implement `ring_allreduce_bytes_per_rank(tensor_bytes, num_ranks)` returning total bytes sent per rank (`2 * (N - 1) / N * tensor_bytes`, or `0.0` when `num_ranks <= 1`).',
    hint: 'Ring AllReduce consists of a ReduceScatter phase and an AllGather phase, each moving (N - 1) / N of the tensor.',
    starterCode: `def ring_allreduce_bytes_per_rank(tensor_bytes: int, num_ranks: int) -> float:
    # TODO: Compute bytes sent per rank across ReduceScatter + AllGather
    pass

print("8 GPUs, 1 GB tensor:", ring_allreduce_bytes_per_rank(1_000_000_000, 8))
`,
    solutionCode: `def ring_allreduce_bytes_per_rank(tensor_bytes: int, num_ranks: int) -> float:
    if num_ranks <= 1:
        return 0.0
    return 2.0 * ((num_ranks - 1) / num_ranks) * tensor_bytes
`,
    testCode: makeTestHarness(`
def _t1():
    assert ring_allreduce_bytes_per_rank(1000, 1) == 0.0
_run_case("single rank moves 0 bytes", _t1)

def _t2():
    got = ring_allreduce_bytes_per_rank(1000, 2)
    assert abs(got - 1000.0) < 1e-6, f"Expected 1000.0, got {got}"
_run_case("2 ranks move 1x tensor_bytes", _t2)

def _t3():
    got = ring_allreduce_bytes_per_rank(800, 8)
    assert abs(got - 1400.0) < 1e-6, f"Expected 1400.0, got {got}"
_run_case("8 ranks move 2*(7/8)*tensor_bytes", _t3)
`),
  },

  'orchestration-slurm-launchers': {
    id: 'global-batch-solver',
    title: 'SLURM Global Batch & Grad-Accum Solver',
    prompt:
      'Implement `compute_grad_accum(global_batch_size, micro_batch_size, dp_world_size)`. Raise `ValueError` if `global_batch_size` is not evenly divisible by `micro_batch_size * dp_world_size`.',
    hint: 'Compute `step_batch = micro_batch_size * dp_world_size`. Check `global_batch_size % step_batch != 0`.',
    starterCode: `def compute_grad_accum(global_batch_size: int, micro_batch_size: int, dp_world_size: int) -> int:
    # TODO: Validate divisibility and return gradient accumulation steps
    pass

print("Grad accum steps:", compute_grad_accum(1024, 4, 64))
`,
    solutionCode: `def compute_grad_accum(global_batch_size: int, micro_batch_size: int, dp_world_size: int) -> int:
    step_batch = micro_batch_size * dp_world_size
    if step_batch <= 0 or global_batch_size % step_batch != 0:
        raise ValueError("global_batch_size must be divisible by micro_batch_size * dp_world_size")
    return global_batch_size // step_batch
`,
    testCode: makeTestHarness(`
def _t1():
    assert compute_grad_accum(1024, 4, 64) == 4
_run_case("divisible global batch returns integer steps", _t1)

def _t2():
    raised = False
    try:
        compute_grad_accum(1000, 4, 64)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for non-divisible batch size"
_run_case("raises ValueError when not divisible", _t2)
`),
  },

  'training-dtype': {
    id: 'mixed-precision-memory',
    title: 'Mixed-Precision Training Memory Calculator',
    prompt:
      'Implement `mixed_precision_training_gib(params_billions, include_master_weights=True)`. With master weights: 2B params + 2B grads + 4B fp32 master + 8B Adam states = 16 B/param; without master weights: 8 B/param.',
    hint: 'total_bytes = params_billions * 1e9 * (16 if include_master_weights else 8). Divide by 1024**3 for GiB.',
    starterCode: `def mixed_precision_training_gib(params_billions: float, include_master_weights: bool = True) -> float:
    # TODO: Return model + grad + optimizer state memory in GiB
    pass

print("7B AMP GiB:", round(mixed_precision_training_gib(7.0, True), 2))
`,
    solutionCode: `def mixed_precision_training_gib(params_billions: float, include_master_weights: bool = True) -> float:
    bytes_per_param = 16 if include_master_weights else 8
    return (params_billions * 1e9 * bytes_per_param) / (1024 ** 3)
`,
    testCode: makeTestHarness(`
def _t1():
    expected = (7e9 * 16) / (1024 ** 3)
    got = mixed_precision_training_gib(7.0, True)
    assert abs(got - expected) < 1e-4, f"Expected {expected}, got {got}"
_run_case("7B with fp32 master weights (16 B/param)", _t1)

def _t2():
    expected = (7e9 * 8) / (1024 ** 3)
    got = mixed_precision_training_gib(7.0, False)
    assert abs(got - expected) < 1e-4, f"Expected {expected}, got {got}"
_run_case("7B without fp32 master weights (8 B/param)", _t2)
`),
  },

  'training-model-parallelism': {
    id: '3d-parallelism-topology',
    title: '3D Parallelism Topology & Rank Mapping',
    prompt:
      'Implement `compute_dp_degree(total_gpus, tp, pp)` (raise `ValueError` if not divisible) and `rank_coords(global_rank, tp, pp)` returning `(dp_rank, pp_rank, tp_rank)` with innermost TP, middle PP, outermost DP.',
    hint: 'tp_rank = global_rank % tp, pp_rank = (global_rank // tp) % pp, dp_rank = global_rank // (tp * pp).',
    starterCode: `def compute_dp_degree(total_gpus: int, tp: int, pp: int) -> int:
    # TODO: Validate total_gpus % (tp * pp) == 0 and return DP degree
    pass

def rank_coords(global_rank: int, tp: int, pp: int) -> tuple:
    # TODO: Return (dp_rank, pp_rank, tp_rank)
    pass

print("DP degree (64 GPUs, TP=8, PP=2):", compute_dp_degree(64, 8, 2))
print("Rank 19 coords:", rank_coords(19, 8, 2))
`,
    solutionCode: `def compute_dp_degree(total_gpus: int, tp: int, pp: int) -> int:
    model_parallel = tp * pp
    if model_parallel <= 0 or total_gpus % model_parallel != 0:
        raise ValueError("total_gpus must be divisible by tp * pp")
    return total_gpus // model_parallel

def rank_coords(global_rank: int, tp: int, pp: int) -> tuple:
    tp_rank = global_rank % tp
    pp_rank = (global_rank // tp) % pp
    dp_rank = global_rank // (tp * pp)
    return (dp_rank, pp_rank, tp_rank)
`,
    testCode: makeTestHarness(`
def _t1():
    assert compute_dp_degree(64, 8, 2) == 4
_run_case("compute_dp_degree returns 4 for 64/(8*2)", _t1)

def _t2():
    raised = False
    try:
        compute_dp_degree(60, 8, 2)
    except ValueError:
        raised = True
    assert raised
_run_case("compute_dp_degree raises ValueError on mismatch", _t2)

def _t3():
    assert rank_coords(19, 8, 2) == (1, 0, 3)
    assert rank_coords(11, 8, 2) == (0, 1, 3)
_run_case("rank_coords maps (dp, pp, tp) accurately", _t3)
`),
  },

  'training-performance': {
    id: 'mfu-calculator',
    title: 'Model FLOPs Utilization (MFU) Lab',
    prompt:
      'Implement `compute_mfu(tokens_per_sec_per_gpu, num_params, gpu_peak_tflops)` using the standard dense Transformer approximation `6 * num_params` FLOPs per token.',
    hint: 'achieved_flops = 6 * num_params * tokens_per_sec_per_gpu. peak_flops = gpu_peak_tflops * 1e12.',
    starterCode: `def compute_mfu(tokens_per_sec_per_gpu: float, num_params: float, gpu_peak_tflops: float) -> float:
    # TODO: Return MFU ratio (e.g., 0.45 for 45% utilization)
    pass

print("7B @ 12k tok/s on 989 TFLOPS H100:", f"{compute_mfu(12000, 7e9, 989):.1%}")
`,
    solutionCode: `def compute_mfu(tokens_per_sec_per_gpu: float, num_params: float, gpu_peak_tflops: float) -> float:
    achieved_flops = 6.0 * num_params * tokens_per_sec_per_gpu
    peak_flops = gpu_peak_tflops * 1e12
    return achieved_flops / peak_flops
`,
    testCode: makeTestHarness(`
def _t1():
    got = compute_mfu(10000.0, 7e9, 1000.0)
    expected = (6.0 * 7e9 * 10000.0) / 1e15
    assert abs(got - expected) < 1e-6, f"Expected {expected}, got {got}"
_run_case("compute_mfu uses 6*N*tokens/sec / peak", _t1)
`),
  },

  'training-hparams': {
    id: 'cosine-lr-warmup',
    title: 'Cosine LR Schedule with Linear Warmup',
    prompt:
      'Implement `cosine_lr(step, total_steps, warmup_steps, max_lr, min_lr=0.0)` with linear warmup for `step < warmup_steps`, cosine decay up to `total_steps`, and `min_lr` afterwards.',
    hint: 'Import `math`. For cosine phase: `progress = (step - warmup_steps) / (total_steps - warmup_steps)` and `0.5 * (1 + math.cos(math.pi * progress))`.',
    starterCode: `import math

def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 0.0) -> float:
    # TODO: Implement linear warmup + cosine decay schedule
    pass

for s in [0, 50, 100, 550, 1000]:
    print(f"step={s}: lr={cosine_lr(s, 1000, 100, 3e-4, 3e-5):.6f}")
`,
    solutionCode: `import math

def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float = 0.0) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step / warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)
`,
    testCode: makeTestHarness(`
def _t1():
    assert abs(cosine_lr(50, 1000, 100, 3e-4, 3e-5) - 1.5e-4) < 1e-9
_run_case("linear warmup midpoint", _t1)

def _t2():
    assert abs(cosine_lr(100, 1000, 100, 3e-4, 3e-5) - 3e-4) < 1e-9
_run_case("peak LR at end of warmup", _t2)

def _t3():
    assert abs(cosine_lr(550, 1000, 100, 3e-4, 3e-5) - 1.65e-4) < 1e-9
_run_case("cosine midpoint averages max_lr and min_lr", _t3)

def _t4():
    assert abs(cosine_lr(1200, 1000, 100, 3e-4, 3e-5) - 3e-5) < 1e-9
_run_case("clamps to min_lr past total_steps", _t4)
`),
  },

  inference: {
    id: 'kv-cache-calculator',
    title: 'KV Cache Memory Lab (MHA vs. GQA)',
    prompt:
      'Implement `kv_cache_bytes(batch_size, seq_len, num_layers, num_kv_heads, head_dim, bytes_per_elem=2)` to measure how Grouped-Query Attention (fewer `num_kv_heads`) shrinks KV cache RAM.',
    hint: 'Multiply 2 (Key + Value) * batch_size * seq_len * num_layers * num_kv_heads * head_dim * bytes_per_elem.',
    starterCode: `def kv_cache_bytes(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
    # TODO: Return total KV cache size in bytes
    pass

mha = kv_cache_bytes(1, 8192, 32, 32, 128) / (1024 ** 3)
gqa = kv_cache_bytes(1, 8192, 32, 8, 128) / (1024 ** 3)
print(f"MHA: {mha:.2f} GiB vs GQA (8 KV heads): {gqa:.2f} GiB")
`,
    solutionCode: `def kv_cache_bytes(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
    return 2 * batch_size * seq_len * num_layers * num_kv_heads * head_dim * bytes_per_elem
`,
    testCode: makeTestHarness(`
def _t1():
    got = kv_cache_bytes(1, 4096, 32, 32, 128, 2)
    expected = 2 * 1 * 4096 * 32 * 32 * 128 * 2
    assert got == expected, f"Expected {expected}, got {got}"
_run_case("MHA KV cache exact byte count", _t1)

def _t2():
    mha = kv_cache_bytes(4, 8192, 32, 32, 128, 2)
    gqa = kv_cache_bytes(4, 8192, 32, 8, 128, 2)
    assert mha == 4 * gqa
_run_case("GQA 4x reduction verified", _t2)
`),
  },

  'debug-pytorch': {
    id: 'grad-norm-and-nan-guard',
    title: 'Gradient Norm Clipping & NaN/Inf Guard',
    prompt:
      'Implement `has_non_finite(grads)` returning True if any value is NaN/Inf, and `clip_grad_norm(grads, max_norm)` returning `(total_norm, clipped_list)` scaling grads when `total_norm > max_norm`.',
    hint: 'Use `math.isnan(g) or math.isinf(g)` and `total_norm = math.sqrt(sum(g * g for g in grads))`.',
    starterCode: `import math

def has_non_finite(grads: list) -> bool:
    # TODO: Detect NaN or Inf values
    pass

def clip_grad_norm(grads: list, max_norm: float) -> tuple:
    # TODO: Return (total_norm, clipped_grads)
    pass

print(clip_grad_norm([3.0, 4.0], max_norm=2.5))
`,
    solutionCode: `import math

def has_non_finite(grads: list) -> bool:
    return any(math.isnan(g) or math.isinf(g) for g in grads)

def clip_grad_norm(grads: list, max_norm: float) -> tuple:
    total_norm = math.sqrt(sum(g * g for g in grads))
    if total_norm > max_norm and total_norm > 0:
        scale = max_norm / total_norm
        return (total_norm, [g * scale for g in grads])
    return (total_norm, list(grads))
`,
    testCode: makeTestHarness(`
def _t1():
    assert has_non_finite([1.0, float("nan")]) is True
    assert has_non_finite([1.0, float("inf")]) is True
    assert has_non_finite([1.0, -2.5]) is False
_run_case("detects NaN and Inf gradients", _t1)

def _t2():
    norm, clipped = clip_grad_norm([3.0, 4.0], 2.5)
    assert abs(norm - 5.0) < 1e-6
    assert abs(clipped[0] - 1.5) < 1e-6 and abs(clipped[1] - 2.0) < 1e-6
_run_case("scales gradients when norm > max_norm", _t2)

def _t3():
    norm, clipped = clip_grad_norm([0.6, 0.8], 2.5)
    assert abs(norm - 1.0) < 1e-6
    assert clipped == [0.6, 0.8]
_run_case("leaves gradients untouched when norm <= max_norm", _t3)
`),
  },

  testing: {
    id: 'numerical-allclose',
    title: 'Numerical Tolerance (`allclose`) Test Helper',
    prompt:
      'Implement `allclose(a, b, rtol=1e-5, atol=1e-8)` matching PyTorch/NumPy tolerance logic: return False if lengths differ, else True iff `abs(x - y) <= atol + rtol * abs(y)` for every pair.',
    hint: 'Check `len(a) != len(b)` first, then iterate with `zip(a, b)`.',
    starterCode: `def allclose(a: list, b: list, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    # TODO: Verify length equality and elementwise tolerance abs(x - y) <= atol + rtol * abs(y)
    pass

print("Close?", allclose([1.000001, 2.0], [1.0, 2.0]))
`,
    solutionCode: `def allclose(a: list, b: list, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= atol + rtol * abs(y) for x, y in zip(a, b))
`,
    testCode: makeTestHarness(`
def _t1():
    assert allclose([1.000001, 2.0], [1.0, 2.0]) is True
_run_case("passes within default rtol/atol", _t1)

def _t2():
    assert allclose([1.01, 2.0], [1.0, 2.0]) is False
_run_case("fails outside tolerance", _t2)

def _t3():
    assert allclose([1.0], [1.0, 2.0]) is False
_run_case("fails on shape/length mismatch", _t3)
`),
  },

  'dl-part-1-neural-networks': {
    id: 'dl-sigmoid-bce',
    title: 'Sigmoid & Binary Cross-Entropy Loss Lab',
    prompt:
      'Implement `sigmoid(z)` (`1 / (1 + math.exp(-z))`) and `binary_cross_entropy(y_true, y_pred)` over lists of labels and probabilities (clamp `p` to `[1e-15, 1 - 1e-15]`).',
    hint: 'Use `eps = 1e-15`, `p = min(max(p, eps), 1.0 - eps)`, and average `-(y * math.log(p) + (1 - y) * math.log(1 - p))` over `len(y_true)`.',
    starterCode: `import math

def sigmoid(z: float) -> float:
    # TODO: Return 1 / (1 + exp(-z))
    pass

def binary_cross_entropy(y_true: list, y_pred: list) -> float:
    # TODO: Return mean binary cross-entropy loss across all examples
    pass

print("sigmoid(0):", sigmoid(0.0))
print("BCE:", round(binary_cross_entropy([1, 0], [0.9, 0.1]), 4))
`,
    solutionCode: `import math

def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))

def binary_cross_entropy(y_true: list, y_pred: list) -> float:
    eps = 1e-15
    total = 0.0
    for y, p in zip(y_true, y_pred):
        p_c = min(max(p, eps), 1.0 - eps)
        total += -(y * math.log(p_c) + (1.0 - y) * math.log(1.0 - p_c))
    return total / len(y_true)
`,
    testCode: makeTestHarness(`
def _t1():
    assert abs(sigmoid(0.0) - 0.5) < 1e-6
    assert abs(sigmoid(2.0) - (1.0 / (1.0 + math.exp(-2.0)))) < 1e-6
_run_case("sigmoid(0) == 0.5 and sigmoid(2.0) matches", _t1)

def _t2():
    loss = binary_cross_entropy([1, 0], [0.9, 0.1])
    assert abs(loss - (-math.log(0.9))) < 1e-6
_run_case("binary_cross_entropy exact loss", _t2)

def _t3():
    loss = binary_cross_entropy([1], [0.0])
    assert math.isfinite(loss) and loss > 30.0
_run_case("clamps probabilities to avoid log(0)", _t3)
`),
  },

  'dl-part-2-improving-dnns': {
    id: 'dl-l2-and-dropout',
    title: 'L2 Regularization & Inverted Dropout Lab',
    prompt:
      'Implement `l2_regularization_term(weights, lambd, m)` (`(lambd / (2 * m)) * sum(w*w)`) and `inverted_dropout(activations, mask, keep_prob)` scaling active units by `1 / keep_prob`.',
    hint: 'For inverted dropout: `[a * m_i / keep_prob for a, m_i in zip(activations, mask)]`.',
    starterCode: `def l2_regularization_term(weights: list, lambd: float, m: int) -> float:
    # TODO: Return (lambd / (2 * m)) * sum(w ** 2 for w in weights)
    pass

def inverted_dropout(activations: list, mask: list, keep_prob: float) -> list:
    # TODO: Zero masked units and scale kept units by 1 / keep_prob
    pass

print("L2 penalty:", l2_regularization_term([1.0, -2.0], 0.1, 10))
print("Dropout:", inverted_dropout([2.0, 4.0, 6.0], [1, 0, 1], 0.8))
`,
    solutionCode: `def l2_regularization_term(weights: list, lambd: float, m: int) -> float:
    return (lambd / (2.0 * m)) * sum(w * w for w in weights)

def inverted_dropout(activations: list, mask: list, keep_prob: float) -> list:
    return [(a * m_i) / keep_prob for a, m_i in zip(activations, mask)]
`,
    testCode: makeTestHarness(`
def _t1():
    got = l2_regularization_term([3.0, 4.0], 0.2, 5)
    assert abs(got - 0.5) < 1e-6
_run_case("l2_regularization_term computes Frobenius penalty", _t1)

def _t2():
    got = inverted_dropout([2.0, 4.0, 6.0], [1, 0, 1], 0.5)
    assert abs(got[0] - 4.0) < 1e-6 and got[1] == 0.0 and abs(got[2] - 12.0) < 1e-6
_run_case("inverted_dropout preserves expected activation scale", _t2)
`),
  },

  'dl-part-3-structuring-ml': {
    id: 'dl-precision-recall-f1',
    title: 'Precision, Recall & F1 Evaluation Lab',
    prompt:
      'Implement `classification_metrics(tp, fp, fn)` returning `(precision, recall, f1)`. Return `0.0` safely when a denominator is zero.',
    hint: 'precision = tp / (tp + fp), recall = tp / (tp + fn), f1 = 2 * p * r / (p + r).',
    starterCode: `def classification_metrics(tp: int, fp: int, fn: int) -> tuple:
    # TODO: Return (precision, recall, f1) with zero-division guards
    pass

print("Metrics:", classification_metrics(40, 10, 10))
`,
    solutionCode: `def classification_metrics(tp: int, fp: int, fn: int) -> tuple:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return (precision, recall, f1)
`,
    testCode: makeTestHarness(`
def _t1():
    p, r, f1 = classification_metrics(40, 10, 30)
    assert abs(p - 0.8) < 1e-6
    assert abs(r - (40 / 70)) < 1e-6
    expected_f1 = 2 * p * r / (p + r)
    assert abs(f1 - expected_f1) < 1e-6
_run_case("computes precision, recall, and F1", _t1)

def _t2():
    assert classification_metrics(0, 0, 0) == (0.0, 0.0, 0.0)
_run_case("handles zero denominators safely", _t2)
`),
  },

  'dl-part-4-cnns': {
    id: 'dl-conv2d-output-shape',
    title: 'Conv2D Output Shape & Padding Calculator',
    prompt:
      'Implement `conv2d_output_dim(n_in, kernel_size, padding=0, stride=1)` (`floor((n_in + 2*padding - kernel_size) / stride) + 1`) and `same_padding(kernel_size)` (`(kernel_size - 1) // 2`).',
    hint: 'Use `math.floor((n_in + 2 * padding - kernel_size) / stride) + 1`.',
    starterCode: `import math

def conv2d_output_dim(n_in: int, kernel_size: int, padding: int = 0, stride: int = 1) -> int:
    # TODO: Return output spatial dimension
    pass

def same_padding(kernel_size: int) -> int:
    # TODO: Return symmetric padding for stride=1 to keep spatial size unchanged
    pass

print("32x32, k=3, p=1, s=2 ->", conv2d_output_dim(32, 3, padding=1, stride=2))
`,
    solutionCode: `import math

def conv2d_output_dim(n_in: int, kernel_size: int, padding: int = 0, stride: int = 1) -> int:
    return math.floor((n_in + 2 * padding - kernel_size) / stride) + 1

def same_padding(kernel_size: int) -> int:
    return (kernel_size - 1) // 2
`,
    testCode: makeTestHarness(`
def _t1():
    assert conv2d_output_dim(28, 5, padding=0, stride=1) == 24
    assert conv2d_output_dim(32, 3, padding=1, stride=2) == 16
_run_case("conv2d_output_dim handles valid & strided convolutions", _t1)

def _t2():
    p = same_padding(5)
    assert p == 2 and conv2d_output_dim(64, 5, padding=p, stride=1) == 64
_run_case("same_padding preserves spatial dimensions for stride=1", _t2)
`),
  },

  'dl-part-5-sequence-models': {
    id: 'dl-stable-softmax',
    title: 'Numerically Stable Softmax (Sequence & Attention)',
    prompt:
      'Implement `stable_softmax(logits)` by subtracting `max(logits)` before computing `math.exp(...)` so large sequence/attention logits never overflow.',
    hint: 'm = max(logits); exps = [math.exp(x - m) for x in logits]; total = sum(exps); return [e / total for e in exps].',
    starterCode: `import math

def stable_softmax(logits: list) -> list:
    # TODO: Subtract max(logits) and return normalized probabilities summing to 1.0
    pass

print("Softmax:", [round(p, 4) for p in stable_softmax([1000.0, 1001.0, 999.0])])
`,
    solutionCode: `import math

def stable_softmax(logits: list) -> list:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]
`,
    testCode: makeTestHarness(`
def _t1():
    probs = stable_softmax([1.0, 2.0, 3.0])
    assert abs(sum(probs) - 1.0) < 1e-6
    assert probs[2] > probs[1] > probs[0]
_run_case("probabilities sum to 1 and preserve order", _t1)

def _t2():
    probs = stable_softmax([10000.0, 10000.0])
    assert abs(probs[0] - 0.5) < 1e-6 and abs(probs[1] - 0.5) < 1e-6
_run_case("large logits do not overflow", _t2)
`),
  },
}

export const CURATED_QUIZZES: Record<string, QuizQuestion[]> = {
  'insights-when-to-upgrade-gpus': [
    {
      id: 'u1',
      question: 'What is the primary metric for deciding if a newer GPU generation is worth a higher hourly rental price?',
      options: [
        'Peak advertised FP4 TFLOPS on the spec sheet',
        'Real-world dollar cost per million tokens (or per training step)',
        'Total VRAM capacity regardless of memory bandwidth',
        'TDP wattage alone',
      ],
      correctIndex: 1,
      explanation: 'A faster GPU only saves money if its measured throughput speedup exceeds its hourly price premium ($/1M tokens).',
    },
    {
      id: 'u2',
      question: 'If a B200 costs 1.8x more per hour than an H200, what minimum real-world throughput speedup is needed to break even?',
      options: ['1.2x', '1.5x', '1.8x', '3.6x'],
      correctIndex: 2,
      explanation: 'Break-even occurs when Throughput_new / Throughput_old == Price_new / Price_old (1.8x).',
    },
    {
      id: 'u3',
      question: 'Why might an upgraded GPU deliver less than its theoretical TFLOPS speedup on a fixed workload?',
      options: [
        'Network/communication overhead, CPU data loading, or memory-bandwidth bottlenecks',
        'Python automatically throttles newer GPUs',
        'FP32 weights become larger on newer architectures',
        'Loss scaling is disabled by default',
      ],
      correctIndex: 0,
      explanation: 'End-to-end training is often bottlenecked by AllReduce latency, storage I/O, or small un-fused ops rather than raw matmul TFLOPS.',
    },
  ],

  'compute-accelerator': [
    {
      id: 'ca1',
      question: 'When an operation has low arithmetic intensity (FLOPs per byte moved), what limits its speed?',
      options: [
        'Tensor Core peak TFLOPS',
        'HBM memory bandwidth',
        'PCIe lane width during training step',
        'Disk IOPS',
      ],
      correctIndex: 1,
      explanation: 'Below the roofline ridge point, kernels spend most of their time waiting on HBM reads/writes (memory-bound).',
    },
    {
      id: 'ca2',
      question: 'Which technique directly increases arithmetic intensity for elementwise chains like LayerNorm + Dropout + Residual?',
      options: [
        'Reducing batch size to 1',
        'Kernel fusion (keeping intermediates in SRAM/registers)',
        'Casting weights to FP64',
        'Disabling Tensor Cores',
      ],
      correctIndex: 1,
      explanation: 'Fusing operations avoids round-tripping intermediate tensors to off-chip HBM, dramatically improving memory efficiency.',
    },
    {
      id: 'ca3',
      question: 'Why are large dense matrix multiplications (GEMMs) typically compute-bound on modern GPUs?',
      options: [
        'Data reuse across tiles gives O(N) arithmetic intensity',
        'GEMMs bypass GPU memory completely',
        'GEMMs execute on the host CPU',
        'GEMMs use zero registers',
      ],
      correctIndex: 0,
      explanation: 'Because each loaded tile participates in many multiply-adds, FLOPs grow cubically while memory traffic grows quadratically.',
    },
  ],

  storage: [
    {
      id: 'st1',
      question: 'Why is local NVMe scratch storage preferred over shared network filesystems for shuffling datasets when nodes have fast local SSDs?',
      options: [
        'Local NVMe avoids shared metadata/network contention across hundreds of nodes',
        'Network filesystems cannot store binary files',
        'NVMe automatically tokenizes text',
        'Shared filesystems only work with FP16',
      ],
      correctIndex: 0,
      explanation: 'Hundreds of ranks hammering a shared Lustre/NFS metadata server with small random reads can stall the entire cluster.',
    },
    {
      id: 'st2',
      question: 'How can you prevent multi-minute training stalls while saving multi-hundred-GB checkpoints?',
      options: [
        'Save checkpoints only at epoch 100',
        'Use asynchronous checkpointing (stage to CPU RAM, flush to disk in background)',
        'Run `sync` after every optimizer step',
        'Disable Adam momentum buffers',
      ],
      correctIndex: 1,
      explanation: 'Async checkpointing copies state to host memory quickly so GPUs resume training while background threads write to storage.',
    },
    {
      id: 'st3',
      question: 'What tool is commonly used to benchmark sequential and random filesystem read/write throughput?',
      options: ['fio', 'nccl-tests', 'nvidia-smi', 'pytest'],
      correctIndex: 0,
      explanation: '`fio` (Flexible I/O Tester) measures sequential/random bandwidth and IOPS across local NVMe and shared parallel filesystems.',
    },
  ],

  'network-comms': [
    {
      id: 'nc1',
      question: 'Which collective sums gradients from every rank and distributes the identical result back to every rank?',
      options: ['Broadcast', 'Scatter', 'AllReduce', 'Gather'],
      correctIndex: 2,
      explanation: 'AllReduce reduces values across all ranks and leaves the full reduced tensor on every rank.',
    },
    {
      id: 'nc2',
      question: 'Which two collectives together form a Ring AllReduce (and are used directly in ZeRO/FSDP)?',
      options: [
        'Broadcast + Gather',
        'ReduceScatter + AllGather',
        'AllToAll + Scatter',
        'Send + Recv only',
      ],
      correctIndex: 1,
      explanation: 'ReduceScatter shards and reduces gradients across ranks; AllGather reconstructs full shards when needed.',
    },
    {
      id: 'nc3',
      question: 'Which collective is the primary bottleneck in Mixture-of-Experts (MoE) Expert Parallelism?',
      options: ['AllToAll', 'Broadcast', 'Barrier', 'Reduce'],
      correctIndex: 0,
      explanation: 'Routing tokens to experts hosted on different GPUs requires personalized AllToAll token exchanges.',
    },
  ],

  'orchestration-slurm-launchers': [
    {
      id: 'sl1',
      question: 'Which SLURM directive requests the number of nodes for a multi-node job?',
      options: ['#SBATCH --cpus-per-task', '#SBATCH --nodes', '#SBATCH --mem', '#SBATCH --gres=gpu'],
      correctIndex: 1,
      explanation: '`--nodes` specifies how many compute nodes SLURM allocates to the job.',
    },
    {
      id: 'sl2',
      question: 'Why do multi-node PyTorch jobs set `MASTER_ADDR` and `MASTER_PORT` before launching `torchrun` or `srun`?',
      options: [
        'To configure CUDA kernel compilation flags',
        'So worker ranks can rendezvous with rank 0 to form the c10d process group',
        'To specify the HuggingFace Hub token',
        'To allocate NVMe scratch space',
      ],
      correctIndex: 1,
      explanation: 'Distributed ranks connect to the TCPStore at `MASTER_ADDR:MASTER_PORT` to exchange addresses and initialize NCCL.',
    },
    {
      id: 'sl3',
      question: 'If you keep `global_batch_size` constant and double `dp_world_size`, what happens to `grad_accum`?',
      options: ['Doubles', 'Halves', 'Quadruples', 'Stays unchanged'],
      correctIndex: 1,
      explanation: 'Since `global_batch = micro_batch * dp_world_size * grad_accum`, doubling DP halves the required accumulation steps.',
    },
  ],

  'training-dtype': [
    {
      id: 'dt1',
      question: 'Why does BF16 outperform FP16 for LLM training stability without requiring loss scaling?',
      options: [
        'BF16 has 8 exponent bits (same dynamic range as FP32)',
        'BF16 uses 32 bits in memory',
        'BF16 has higher mantissa precision than FP32',
        'BF16 skips backpropagation',
      ],
      correctIndex: 0,
      explanation: 'BF16 trades mantissa bits (7 vs 10 in FP16) for 8 exponent bits, matching FP32 dynamic range and avoiding FP16 underflow/overflow.',
    },
    {
      id: 'dt2',
      question: 'What is the typical total memory per parameter for AdamW mixed-precision training (bf16 weights/grads + fp32 master + fp32 m/v)?',
      options: ['4 bytes', '8 bytes', '16 bytes', '32 bytes'],
      correctIndex: 2,
      explanation: '2B (bf16 weight) + 2B (bf16 grad) + 4B (fp32 master) + 4B (m) + 4B (v) = 16 bytes per parameter.',
    },
    {
      id: 'dt3',
      question: 'In FP8 formats, what is the key difference between E4M3 and E5M2?',
      options: [
        'E4M3 has higher precision (more mantissa bits) for forward/weights; E5M2 has wider range for gradients',
        'E4M3 is integer-only; E5M2 is float',
        'E5M2 uses 16 bits',
        'They are identical encodings',
      ],
      correctIndex: 0,
      explanation: 'E4M3 favors precision (3 mantissa bits) for activations/weights, while E5M2 favors dynamic range (5 exponent bits) for gradients.',
    },
  ],

  'training-model-parallelism': [
    {
      id: 'mp1',
      question: 'Why should Tensor Parallelism (TP) usually stay within a single node (e.g., TP <= 8)?',
      options: [
        'PyTorch forbids TP across nodes',
        'TP requires frequent blocking AllReduce calls on every layer, needing NVLink bandwidth',
        'TP only works with CPU memory',
        'TP increases batch size exponentially',
      ],
      correctIndex: 1,
      explanation: 'TP synchronizes activations multiple times per transformer block; crossing slower inter-node links destroys scaling.',
    },
    {
      id: 'mp2',
      question: 'Which parallelism strategy shards model parameters, gradients, and optimizer states across data-parallel ranks without splitting individual layer matmuls?',
      options: ['Pipeline Parallelism', 'ZeRO / FSDP', 'Context Parallelism', 'Expert Parallelism'],
      correctIndex: 1,
      explanation: 'ZeRO (Stages 1/2/3) and PyTorch FSDP shard state across DP ranks and AllGather weights just-in-time.',
    },
    {
      id: 'mp3',
      question: 'What causes the "bubble" overhead in naive Pipeline Parallelism (PP)?',
      options: [
        'GPUs sitting idle waiting for forward/backward micro-batches from adjacent stages',
        'Gradient clipping failing on rank 0',
        'Tokenizer vocabulary mismatch',
        'Checkpoints compressed with gzip',
      ],
      correctIndex: 0,
      explanation: 'Increasing micro-batches (1F1B or interleaved schedules) shrinks the pipeline bubble fraction.',
    },
  ],

  'training-performance': [
    {
      id: 'tp1',
      question: 'Which metric measures what fraction of theoretical GPU peak FLOPs your training loop actually achieves end-to-end?',
      options: ['Perplexity', 'MFU (Model FLOPs Utilization)', 'BLEU', 'Swap rate'],
      correctIndex: 1,
      explanation: 'MFU = achieved model FLOPs/sec divided by peak hardware FLOPs/sec.',
    },
    {
      id: 'tp2',
      question: 'Why does padding sequence lengths or vocabulary sizes to multiples of 64 or 128 improve throughput?',
      options: [
        'It reduces dataset disk size',
        'Tensor Cores achieve peak efficiency when matrix dimensions align with tile sizes',
        'It disables gradient synchronization',
        'It eliminates optimizer state memory',
      ],
      correctIndex: 1,
      explanation: 'Aligned tensor dimensions match hardware MMA tile shapes and prevent slow fallback kernels.',
    },
    {
      id: 'tp3',
      question: 'How does Activation Checkpointing (Gradient Checkpointing) trade compute for memory?',
      options: [
        'Discards intermediate activations during forward and recomputes them during backward',
        'Moves optimizer states to NVMe',
        'Quantizes gradients to int4',
        'Drops 50% of attention heads',
      ],
      correctIndex: 0,
      explanation: 'Recomputing activations in backward adds ~1 extra forward pass of compute while slashing activation memory.',
    },
  ],

  'training-hparams': [
    {
      id: 'hp1',
      question: 'Why is linear learning-rate warmup used at the start of LLM pretraining?',
      options: [
        'To heat up the GPUs before Tensor Cores engage',
        'To prevent huge early gradient updates from destabilizing random initial weights and Adam variance estimates',
        'To skip the first epoch of data',
        'To shrink the vocabulary size',
      ],
      correctIndex: 1,
      explanation: 'Early steps have noisy/large gradients and uncalibrated Adam second-moment estimates; warmup stabilizes early optimization.',
    },
    {
      id: 'hp2',
      question: 'What is a typical minimum LR floor at the end of a cosine decay schedule for LLM pretraining?',
      options: ['10x max_lr', '0.1x (10%) of max_lr', 'Equal to batch size', '1.0'],
      correctIndex: 1,
      explanation: 'Many LLM runs decay to ~10% of peak LR (e.g., 3e-4 -> 3e-5) rather than 0 so late updates remain effective.',
    },
    {
      id: 'hp3',
      question: 'Why is weight decay typically excluded from LayerNorm/RMSNorm gains and bias terms?',
      options: [
        'Applying weight decay to 1D normalization scales/biases can hurt representation capacity without regularizing matrix norms',
        'PyTorch throws a RuntimeError',
        'Normalization layers have no gradients',
        'It doubles VRAM usage',
      ],
      correctIndex: 0,
      explanation: 'Standard practice decouples weight decay so it regularizes 2D+ weight matrices while leaving biases and norm parameters un-decayed.',
    },
  ],

  inference: [
    {
      id: 'inf1',
      question: 'Which phase of LLM inference is primarily compute-bound vs. memory-bandwidth-bound?',
      options: [
        'Prefill is compute-bound; autoregressive decode is memory-bandwidth-bound',
        'Prefill is memory-bound; decode is compute-bound',
        'Both are strictly CPU-bound',
        'Both are disk-bound',
      ],
      correctIndex: 0,
      explanation: 'Prefill processes all prompt tokens in parallel (large GEMMs); decode generates 1 token/step per sequence, streaming weights + KV cache.',
    },
    {
      id: 'inf2',
      question: 'How does Grouped-Query Attention (GQA) reduce inference memory pressure?',
      options: [
        'By sharing fewer Key/Value heads across groups of Query heads, shrinking KV cache size',
        'By removing the softmax operation',
        'By doubling the number of layers',
        'By forcing batch size = 1',
      ],
      correctIndex: 0,
      explanation: 'KV cache scales linearly with `num_kv_heads`; GQA cuts KV cache size and memory-bandwidth reads proportionally.',
    },
    {
      id: 'inf3',
      question: 'Why did PagedAttention (vLLM) dramatically improve serving throughput?',
      options: [
        'Eliminates contiguous KV-cache memory fragmentation so higher batch sizes fit in VRAM',
        'Replaces GPUs with CPUs',
        'Compresses weights to 1-bit at load time',
        'Runs inference without attention',
      ],
      correctIndex: 0,
      explanation: 'Paging KV blocks like virtual memory avoids reserving worst-case `max_seq_len` per request, enabling much larger continuous batches.',
    },
  ],

  'debug-pytorch': [
    {
      id: 'dp1',
      question: 'Which environment variable forces CUDA kernels to report errors at the exact offending line instead of asynchronously later?',
      options: ['CUDA_LAUNCH_BLOCKING=1', 'OMP_NUM_THREADS=1', 'TOKENIZERS_PARALLELISM=true', 'PYTORCH_JIT=0'],
      correctIndex: 0,
      explanation: '`CUDA_LAUNCH_BLOCKING=1` serializes kernel launches so Python stack traces pinpoint the exact failing operation.',
    },
    {
      id: 'dp2',
      question: 'What happens if a distributed training job hits an unhandled exception on only 1 out of 64 ranks?',
      options: [
        'The remaining 63 ranks may hang indefinitely at the next NCCL collective until timeout',
        'PyTorch automatically migrates the process to CPU',
        'NCCL skips that rank silently',
        'The loss becomes zero',
      ],
      correctIndex: 0,
      explanation: 'Collective mismatches or single-rank crashes leave peers waiting at barriers/AllReduce until `TORCH_NCCL_ASYNC_ERROR_HANDLING` or timeout fires.',
    },
    {
      id: 'dp3',
      question: 'Why does gradient norm clipping help prevent loss spikes?',
      options: [
        'It caps step magnitude when an anomalous batch produces an extreme gradient norm',
        'It removes NaN values from the dataset',
        'It doubles the learning rate',
        'It converts FP32 to FP8',
      ],
      correctIndex: 0,
      explanation: 'Scaling gradients down whenever `||g|| > max_norm` keeps parameter updates bounded during transient gradient explosions.',
    },
  ],

  testing: [
    {
      id: 'ts1',
      question: 'Why shouldn’t floating-point GPU tensor tests use exact `==` equality?',
      options: [
        'Non-associative parallel reductions and mixed precision introduce small rounding differences',
        'Python does not support `==` on floats',
        'GPUs only compute integers',
        'PyTorch randomizes outputs on every read',
      ],
      correctIndex: 0,
      explanation: 'Different reduction orders across CUDA kernels produce tiny ULP differences, so `torch.testing.assert_close` / `allclose` is required.',
    },
    {
      id: 'ts2',
      question: 'Why are "tiny synthetic models" (few layers, small hidden dim) essential in ML engineering CI?',
      options: [
        'They verify end-to-end training, checkpointing, and distributed logic in seconds on small GPUs/CPUs',
        'They achieve better MMLU scores than 70B models',
        'They eliminate the need for unit tests',
        'They require 8x H100 nodes',
      ],
      correctIndex: 0,
      explanation: 'Tiny models catch shape, checkpoint, and collective bugs immediately before spending expensive cluster hours.',
    },
    {
      id: 'ts3',
      question: 'In `abs(a - b) <= atol + rtol * abs(b)`, what does `atol` protect against?',
      options: [
        'Comparisons near zero where `rtol * abs(b)` approaches 0',
        'Large tensors exceeding VRAM',
        'Syntax errors in Python',
        'Integer overflow',
      ],
      correctIndex: 0,
      explanation: 'When `b` is near 0, pure relative tolerance becomes impossibly strict; `atol` sets a floor for near-zero values.',
    },
  ],

  'dl-part-1-neural-networks': [
    {
      id: 'dl1_1',
      question: 'Why must a multi-layer neural network use non-linear activation functions (ReLU, tanh, GELU) in hidden layers?',
      options: [
        'Composing purely linear layers collapses into a single linear transformation',
        'Linear layers cannot be multiplied as matrices',
        'Non-linear activations eliminate the need for weights',
        'GPUs only execute ReLU instructions',
      ],
      correctIndex: 0,
      explanation: 'Any composition of linear functions is still linear, so hidden layers add zero expressive power without non-linearities.',
    },
    {
      id: 'dl1_2',
      question: 'Why is random weight initialization (not all zeros) required for multi-unit hidden layers?',
      options: [
        'All-zero initialization causes symmetry where every hidden unit computes the exact same feature and gradient',
        'Zero weights cause syntax errors in NumPy',
        'Random weights double the learning rate',
        'Bias terms must always equal 1',
      ],
      correctIndex: 0,
      explanation: 'Breaking symmetry ensures different neurons learn distinct features during backpropagation.',
    },
    {
      id: 'dl1_3',
      question: 'What is the main advantage of vectorizing forward/backward passes over `m` training examples instead of Python `for` loops?',
      options: [
        'SIMD/GPU matrix operations run orders of magnitude faster than explicit Python loops',
        'Vectorization reduces dataset size on disk',
        'It removes the cost function',
        'It eliminates validation error automatically',
      ],
      correctIndex: 0,
      explanation: 'Vectorized BLAS/GPU matrix operations execute in parallel across thousands of cores without Python interpreter overhead.',
    },
  ],

  'dl-part-2-improving-dnns': [
    {
      id: 'dl2_1',
      question: 'If your model has 1% training error and 15% dev/validation error (vs. ~0.5% human error), what is the primary issue?',
      options: ['High variance (overfitting)', 'High bias (underfitting)', 'Wrong test set format', 'Vanishing learning rate'],
      correctIndex: 0,
      explanation: 'A large gap between training error and dev error indicates high variance; regularization or more training data helps.',
    },
    {
      id: 'dl2_2',
      question: 'Why does Batch Normalization speed up and stabilize deep network training?',
      options: [
        'It normalizes layer pre-activations across each mini-batch and smooths the optimization landscape',
        'It deletes half of the network layers',
        'It converts classification into clustering',
        'It removes the need for an optimizer',
      ],
      correctIndex: 0,
      explanation: 'By keeping activation distributions bounded and well-conditioned, higher learning rates work reliably.',
    },
    {
      id: 'dl2_3',
      question: 'What happens in inverted dropout during inference (test time)?',
      options: [
        'No units are dropped and no extra scaling is needed because training activations were already divided by `keep_prob`',
        'Every unit is multiplied by 0',
        'Dropout rate is doubled',
        'Weights are re-initialized randomly',
      ],
      correctIndex: 0,
      explanation: 'Scaling by `1 / keep_prob` during training keeps expected activation magnitudes identical at test time.',
    },
  ],

  'dl-part-3-structuring-ml': [
    {
      id: 'dl3_1',
      question: 'Why does Andrew Ng recommend picking a single-number evaluation metric (plus optional satisficing constraints)?',
      options: [
        'It lets teams rank and compare model iterations unambiguously and quickly',
        'It guarantees 100% accuracy',
        'It removes the need for a dev set',
        'It prevents overfitting on the training set',
      ],
      correctIndex: 0,
      explanation: 'Combining metrics like Precision and Recall into F1 (while bounding latency as a satisficing metric) speeds up iteration.',
    },
    {
      id: 'dl3_2',
      question: 'What is the golden rule for choosing your Dev and Test sets?',
      options: [
        'Dev and Test sets must come from the same distribution you care about in production',
        'Test set should come from an easier synthetic distribution',
        'Dev set should be identical to the training set',
        'Only 5 examples are needed in the Dev set',
      ],
      correctIndex: 0,
      explanation: 'If dev/test come from a different distribution than real traffic, your team will optimize for the wrong target.',
    },
    {
      id: 'dl3_3',
      question: 'When doing error analysis on 100 misclassified dev examples, what does counting error categories reveal?',
      options: [
        'Which error source gives the highest ceiling improvement for your engineering effort',
        'Which GPU driver version to install',
        'Exact test set labels',
        'Minimum batch size',
      ],
      correctIndex: 0,
      explanation: 'Quantifying what percentage of errors come from each failure mode prioritizes high-impact fixes.',
    },
  ],

  'dl-part-4-cnns': [
    {
      id: 'dl4_1',
      question: 'Why do ResNet skip (residual) connections allow training networks with 100+ layers?',
      options: [
        'They provide a direct identity gradient path so gradients flow easily without vanishing',
        'They remove all convolutions',
        'They shrink image resolution to 1x1 immediately',
        'They replace backpropagation with k-means',
      ],
      correctIndex: 0,
      explanation: 'Learning `F(x) + x` makes identity mappings trivial and prevents degradation in very deep networks.',
    },
    {
      id: 'dl4_2',
      question: 'What is the main purpose of `1x1` convolutions (Network-in-Network / Inception bottlenecks)?',
      options: [
        'Channel-wise projection to reduce (or expand) depth/compute before expensive 3x3 or 5x5 convolutions',
        'Rotating images by 90 degrees',
        'Computing text embeddings',
        'Increasing spatial width by 2x',
      ],
      correctIndex: 0,
      explanation: '`1x1` convs mix features across channels cheaply and dramatically reduce FLOPs in bottleneck blocks.',
    },
    {
      id: 'dl4_3',
      question: 'In Triplet Loss for Face Recognition (`||f(A) - f(P)||^2 - ||f(A) - f(N)||^2 + alpha <= 0`), what prevents the trivial `f(x) = 0` collapse?',
      options: [
        'The margin `alpha` enforces a minimum separation between positive and negative pairs',
        'Removing the anchor image',
        'Using 0 channels',
        'Setting learning rate to 0',
      ],
      correctIndex: 0,
      explanation: 'Requiring `d(A, P) + alpha <= d(A, N)` forces embeddings of different identities apart by at least `alpha`.',
    },
  ],

  'dl-part-5-sequence-models': [
    {
      id: 'dl5_1',
      question: 'How do GRU and LSTM cells solve the vanishing gradient problem across long sequences compared to vanilla RNNs?',
      options: [
        'Additive cell/memory update paths controlled by update/forget gates preserve gradients over many steps',
        'They drop every other token',
        'They process images only',
        'They replace tanh with step functions',
      ],
      correctIndex: 0,
      explanation: 'Gated additive state updates create highway-like paths across time steps without repeated multiplicative shrinkage.',
    },
    {
      id: 'dl5_2',
      question: 'Why did Attention mechanisms outperform fixed-length encoder-decoder RNNs on long translation sentences?',
      options: [
        'The decoder can attend directly to relevant source hidden states instead of compressing the whole sentence into one fixed vector',
        'Attention uses 0 parameters',
        'Attention removes positional information',
        'Attention runs without softmax',
      ],
      correctIndex: 0,
      explanation: 'Dynamic attention weights eliminate the single-vector information bottleneck on long inputs.',
    },
    {
      id: 'dl5_3',
      question: 'In Transformer self-attention, why are dot products `Q * K^T` divided by `sqrt(d_k)` before softmax?',
      options: [
        'To keep dot-product variance near 1 so softmax does not saturate into tiny gradients for large `d_k`',
        'To double the sequence length',
        'To convert floats to integers',
        'To sort tokens alphabetically',
      ],
      correctIndex: 0,
      explanation: 'Without scaling by `1 / sqrt(d_k)`, large `d_k` pushes softmax inputs into extreme regions with near-zero gradients.',
    },
  ],
}

export const TRACK_FALLBACK_QUIZZES: Record<string, QuizQuestion[]> = {
  foundations: [
    {
      id: 'tf1',
      question: 'What is the core philosophy of the Machine Learning Engineering Open Book?',
      options: [
        'Battle-tested scripts, measurements, and practical debugging for large-scale LLM/VLM systems',
        'Purely theoretical proofs with no code',
        'Frontend web design tutorials',
        'Single-CSV classical linear regression',
      ],
      correctIndex: 0,
      explanation: 'The book compiles real production engineering workflows from training models like BLOOM-176B and IDEFICS-80B.',
    },
    {
      id: 'tf2',
      question: 'Before signing a multi-month GPU cloud contract, what should you validate first?',
      options: [
        'Interconnect speed, storage throughput, SLURM/driver setup, and real-world benchmarked throughput',
        'Only the hourly sticker price per GPU',
        'The provider logo color',
        'Whether root SSH is disabled',
      ],
      correctIndex: 0,
      explanation: 'Slow networking or flaky nodes can easily cut effective cluster utilization in half, dwarfing minor price differences.',
    },
  ],
  hardware: [
    {
      id: 'th1',
      question: 'Which hardware layer typically limits intra-node vs. inter-node Tensor/Data parallelism?',
      options: [
        'NVLink/XGMI inside a node vs. InfiniBand/RoCE Ethernet across nodes',
        'USB-C vs. HDMI',
        'L1 cache vs. SATA HDD',
        'Keyboard polling rate',
      ],
      correctIndex: 0,
      explanation: 'Intra-node GPU fabrics (NVLink/xGMI) deliver ~10x higher bandwidth than cross-node NIC fabrics.',
    },
    {
      id: 'th2',
      question: 'Why must CPU RAM and PCIe/NUMA topology be checked alongside GPU specs?',
      options: [
        'Data loading, CPU checkpoint offloading, and NIC-to-GPU GPUDirect paths depend on NUMA & PCIe affinity',
        'CPUs render the loss curve',
        'GPUs cannot run without swap partitions',
        'NUMA disables CUDA',
      ],
      correctIndex: 0,
      explanation: 'Misaligned NUMA/PCIe lanes throttle host-to-device transfers and dataloader throughput.',
    },
  ],
  orchestration: [
    {
      id: 'to1',
      question: 'What role does SLURM play in large ML training clusters?',
      options: [
        'Allocating nodes/GPUs, scheduling queued jobs, and launching distributed ranks cleanly across hosts',
        'Compiling CUDA PTX kernels',
        'Tokenizing HuggingFace datasets',
        'Quantizing model weights',
      ],
      correctIndex: 0,
      explanation: 'SLURM manages cluster resources, job queues, health checks, and multi-node task launching via `sbatch`/`srun`.',
    },
    {
      id: 'to2',
      question: 'Why are automated node health checks / prolog scripts valuable on multi-node GPU clusters?',
      options: [
        'A single degraded GPU or down IB link can drag down or hang an entire 64-node run',
        'They increase GPU clock speeds above spec',
        'They convert Kubernetes pods to SLURM jobs',
        'They automatically train the model',
      ],
      correctIndex: 0,
      explanation: 'Catching sick nodes before job launch saves hours of wasted cluster compute and debugging.',
    },
  ],
  training: [
    {
      id: 'ttr1',
      question: 'What is the most important habit when investigating a training loss spike or divergence?',
      options: [
        'Log grad norms, activation norms, data batch indices, and correlate changes with deterministic checkpoints',
        'Immediately delete all checkpoints',
        'Increase learning rate 10x',
        'Ignore spikes if training finishes',
      ],
      correctIndex: 0,
      explanation: 'Observability and reproducible checkpoints let you replay and isolate whether the cause is bad data, precision, or LR.',
    },
    {
      id: 'ttr2',
      question: 'Why is deterministic/reproducible seeding helpful even when exact bitwise GPU reproducibility is hard?',
      options: [
        'It makes data ordering, initialization, and bug reproduction predictable across runs',
        'It makes GPUs 2x faster',
        'It removes the need for validation sets',
        'It disables dropout permanently',
      ],
      correctIndex: 0,
      explanation: 'Consistent data sampling and RNG state simplify A/B experiments and regression debugging.',
    },
  ],
  inference: CURATED_QUIZZES.inference,
  development: [
    {
      id: 'td1',
      question: 'What is the fastest way to isolate a suspected multi-GPU bug before debugging on 64 GPUs?',
      options: [
        'Reproduce it with a tiny synthetic model on 1–2 GPUs (or simulated ranks)',
        'Wait 24 hours on the full cluster',
        'Disable all logging',
        'Rewrite the model in assembly',
      ],
      correctIndex: 0,
      explanation: 'Minimal reproductions iterate in seconds instead of waiting in cluster queues.',
    },
    {
      id: 'td2',
      question: 'Which tool captures a GPU timeline showing kernel execution, idle gaps, and NCCL communication overlap?',
      options: ['Nsight Systems (`nsys`) / PyTorch Profiler', 'tar', 'htop', 'curl'],
      correctIndex: 0,
      explanation: '`nsys` and PyTorch Profiler visualize CPU launch overhead, CUDA kernels, and communication overlap.',
    },
  ],
  resources: [
    {
      id: 'tr1',
      question: 'Why are LLM training chronicles and post-mortems valuable for ML engineers?',
      options: [
        'They document real hardware failures, scaling bottlenecks, and lessons that rarely appear in papers',
        'They only list GPU retail prices',
        'They replace Python documentation',
        'They contain pre-trained model weights',
      ],
      correctIndex: 0,
      explanation: 'Engineering logs from large open runs reveal practical pitfalls around stability, networking, and cluster ops.',
    },
    {
      id: 'tr2',
      question: 'How is the Machine Learning Engineering Open Book distributed in addition to Markdown?',
      options: [
        'Built into PDF and EPUB ebooks via mdbook/build scripts',
        'Only via printed flashcards',
        'Only as Docker images',
        'As SQLite dumps',
      ],
      correctIndex: 0,
      explanation: 'The `build/` tooling converts `chapters-md.txt` into HTML, PDF, and EPUB formats.',
    },
  ],
  'deep-learning': [
    {
      id: 'dl_fb1',
      question: 'What are the 5 courses covered in Andrew Ng’s Deep Learning Specialization?',
      options: [
        'Neural Networks & DL, Improving DNNs, Structuring ML Projects, CNNs, and Sequence Models',
        'HTML, CSS, PHP, SQL, and Docker',
        'Only Linear Regression and K-Means',
        'Operating Systems and Compilers',
      ],
      correctIndex: 0,
      explanation: 'The specialization progresses from neural net fundamentals and regularization through project strategy, CNNs, and sequence/attention models.',
    },
    {
      id: 'dl_fb2',
      question: 'Which rule helps teams iterate faster when building real-world deep learning systems?',
      options: [
        'Establish a single-number evaluation metric + fast train/dev/test workflow before tuning complex architectures',
        'Wait 6 months before running the first baseline',
        'Tune hyperparameters on the test set directly',
        'Avoid error analysis',
      ],
      correctIndex: 0,
      explanation: 'Build a simple baseline quickly, measure on a clean dev set, and use error analysis to guide improvements.',
    },
  ],
}

export function getLessonLab(
  slug: string,
  title: string,
  locale: 'en' | 'id' = 'en'
): PythonLab {
  if (CURATED_LABS[slug]) {
    const lab = CURATED_LABS[slug]
    const idMeta = locale === 'id' ? LAB_TRANSLATIONS_ID[lab.id] : undefined
    return idMeta ? { ...lab, ...idMeta } : lab
  }
  return {
    id: `sandbox-${slug}`,
    title: locale === 'id' ? SANDBOX_TRANSLATION_ID.title : 'Interactive Python Scratchpad',
    prompt:
      locale === 'id'
        ? SANDBOX_TRANSLATION_ID.prompt(title)
        : `Experiment with Python calculations, tensor math, or snippets while studying "${title}".`,
    hint:
      locale === 'id'
        ? SANDBOX_TRANSLATION_ID.hint
        : 'Use `print(...)` to inspect intermediate calculations. Pure Python standard library modules (`math`, `statistics`, `json`) are ready immediately.',
    starterCode: `import math

# Scratchpad for: ${title}
# Try modeling batch sizes, memory footprints, or throughput math here:

def bytes_to_gib(num_bytes: float) -> float:
    return num_bytes / (1024 ** 3)

params = 7e9
bf16_weights_gib = bytes_to_gib(params * 2)
print(f"7B BF16 weights: {bf16_weights_gib:.2f} GiB")
`,
    solutionCode: '',
    testCode: '',
    isSandbox: true,
  }
}

export function hasGradedLab(slug: string): boolean {
  return Boolean(CURATED_LABS[slug])
}

export function getLessonQuiz(
  slug: string,
  trackId: string,
  locale: 'en' | 'id' = 'en'
): QuizQuestion[] {
  const base =
    CURATED_QUIZZES[slug] ?? TRACK_FALLBACK_QUIZZES[trackId] ?? TRACK_FALLBACK_QUIZZES.foundations
  if (locale !== 'id') return base
  return base.map((q) => {
    const tr = QUIZ_TRANSLATIONS_ID[q.id]
    return tr ? { ...q, ...tr } : q
  })
}

export function isCodespacesRecommended(trackId: string): boolean {
  return ['hardware', 'orchestration', 'training', 'inference', 'development'].includes(trackId)
}
