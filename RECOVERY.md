# JAX LLM runner — recovery notes (July 16, 2026)

The "JAX Session 1" work ran on a RunPod pod (`root@213.173.104.15:49137`) on July 15, 2026,
20:15–20:43. The pod is offline and its full transcript never synced to this Mac, so the files were
recovered from the Claude Code desktop app's rendered transcript view (the Write/Edit cards, which
retain full contents). Base repo: https://github.com/clay-arras/jax-llm @ `9f69811`.

The session replaced the base class-based model (`AttentionHeadConfig` / `Module` / `Transformer`)
with a functional GPT, added an MFU benchmark harness and a hand-rolled Adam optimizer, and rewrote
the sampler and training loop.

## Recovery status per file

| File        | Status | Notes |
|-------------|--------|-------|
| `model.py`  | ✅ recovered | Functional rewrite. Bodies verbatim; reassembled from an interleaved diff (see caveats). |
| `optim.py`  | ✅ recovered | New file, verbatim (`adam_init`, `adam_update`; b1=0.9, b2=0.95). |
| `bench.py`  | ✅ recovered | New MFU harness (verbatim) + the later `--remat` edit. |
| `sample.py` | ✅ recovered | Fixed-shape padded sampler (verbatim), replaces the base stub. |
| `train.py`  | ✅ recovered | Rewrite: char-level Shakespeare, train/val split, Adam, checkpointing. Reassembled from an interleaved diff. |

### Verification
CPU smoke test (`fused_attn=False`, JAX 0.5.0): init loss **4.144** ≈ log(vocab) **4.174**, finite
grads, Adam step updates params, and the `remat` forward matches the plain forward exactly
(max|Δ| = 0). This mirrors the session's own check ("loss ≈ log(vocab) at init, finite grads,
cuDNN flash attention matches the manual XLA path to bf16 tolerance"). The cuDNN fused-attention
path (`implementation="cudnn"`) was not exercised — it needs a CUDA GPU; this machine is Metal.

### Reconstruction caveats
`model.py` and `train.py` were rendered as interleaved old/new diffs against the base. Every line of
the new code appeared verbatim in that view; what required judgment was assembly, not content:
- `model.py` imports were trimmed to what the functional code uses (`jax`, `jax.numpy`,
  `dataclasses.dataclass`); the base's `abc`/`functools` imports were dropped.
- `train.py`'s `estimate_val_loss` is placed at module scope (it only touches module globals);
  the diff's mangled indentation left its exact scope ambiguous.
- Two-stage edits were resolved to their final state: `forward` uses the simplified typed-key
  `lax.scan` and the `cfg.remat` `jax.checkpoint` wrap; `train.py` uses the `last_it/last_time`
  timing (not the earlier `window_start`); `flops_per_token` takes an explicit `seqlen`.

## Benchmark findings (from the transcript)

- MFU denominator `PEAK_BF16_TFLOPS = 147.2` (dense BF16, derived from the card's 1178 FP4-sparse AI
  TOPS and confirmed against the NVIDIA RTX Blackwell PRO architecture whitepaper).
- **37% MFU** on the medium config with remat + a bigger batch; **40.5% MFU** after a `dot_general`
  precision ("dots policy") change. Session was investigating power-throttling and a wider model for
  better tensor-core utilization when it ended.

## Original task constraints (carry forward if rebuilding)

Do not `git push`. No code comments. Human-looking naming/style.
