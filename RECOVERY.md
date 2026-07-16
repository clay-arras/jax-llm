# JAX LLM runner — partial recovery (July 16, 2026)

The "JAX Session 1" work ran on a RunPod pod (`root@213.173.104.15:49137`, transcript
`/root/.claude/projects/-root/9a6d6758-...jsonl`) on July 15, 2026, 20:15–20:43. The pod is
offline and its full transcript never synced to this Mac (only a 10-line stub did), so byte-level
reconstruction from local files was not possible. The contents below were recovered from the
Claude Code desktop app's rendered transcript view (Write/Edit cards), which is the only place the
file contents still exist outside the dead pod.

Base repo: https://github.com/clay-arras/jax-llm @ `9f69811`. The session replaced the base's
class-based model (`AttentionHeadConfig` / `Module` / `Transformer`) with a functional GPT
(`GPTConfig` + `init_params`/`forward`/`loss_fn`), added an MFU benchmark harness and an Adam
optimizer, and rewrote the sampler and training loop.

## Recovery status per file

| File        | Status              | Notes |
|-------------|---------------------|-------|
| `bench.py`  | ✅ fully recovered  | New file, complete verbatim. MFU harness (the centerpiece). |
| `sample.py` | ✅ fully recovered  | Rewrite complete; replaces the base 3-line stub. |
| `model.py`  | ⚠️ fragments only   | Base (class-based) left intact on this branch. Recovered functional-rewrite fragments below — NOT a runnable file. |
| `optim.py`  | ❌ not recovered    | New file (`adam_init`, `adam_update`), imported by `bench.py`. No contents captured. |
| `train.py`  | ❌ not recovered    | Rewritten for the functional model + char-level Shakespeare + checkpointing. Base version left intact. |

Because `optim.py` and the functional `model.py` are incomplete, the tree does **not** run as-is.
`bench.py`/`sample.py` are preserved as recovered source. Restoring the pod (if only *stopped*,
not terminated) remains the only way to get the missing pieces exactly.

## Recovered `model.py` fragments (verbatim, from the transcript view)

These are the only parts of the functional rewrite that were captured. The rest of the module
(`GPTConfig`, `init_params`, `attention`, `mlp`, `rmsnorm`, `dropout`, `loss_fn`, the embedding
head of `forward`, and any `jax.checkpoint`/remat wrapping) was not in the recovered view.

`param_count` and `flops_per_token` (edited to take an explicit `seqlen`):

```python
def param_count(params):
    return sum(p.size for p in jax.tree.leaves(params))


def flops_per_token(cfg: GPTConfig, params, seqlen: int) -> float:
    n = param_count(params) - params["pos_embd"].size
    return 6 * n + 12 * cfg.n_layer * seqlen * cfg.n_embd
```

Tail of `forward` — bf16 cast, dropout-keyed `lax.scan` over stacked blocks (train path) vs. a
plain scan (eval path), final RMSNorm, and weight-tied output projection:

```python
    x = x.astype(jnp.bfloat16)
    train = key is not None and cfg.dropout > 0.0
    layer_keys = (
        jax.random.split(key, cfg.n_layer)
        if train
        else jnp.zeros((cfg.n_layer, 2), jnp.uint32)
    )
    if train:
        def block_step(x, layer):
            blk, lk = layer
            k1, k2 = jax.random.split(lk)
            x = x + dropout(attention(cfg, blk, rmsnorm(x, blk["ln1"])), cfg.dropout, k1)
            x = x + dropout(mlp(blk, rmsnorm(x, blk["ln2"])), cfg.dropout, k2)
            return x, None
        x, _ = jax.lax.scan(block_step, x, (params["blocks"], layer_keys))
    else:
        def block_step(x, blk):
            x = x + attention(cfg, blk, rmsnorm(x, blk["ln1"]))
            x = x + mlp(blk, rmsnorm(x, blk["ln2"]))
            return x, None
        x, _ = jax.lax.scan(block_step, x, params["blocks"])
    x = rmsnorm(x, params["ln_f"])
    return x @ params["tok_embd"].T.astype(x.dtype)
```

An earlier intermediate version of this block passed `jax.random.key_data(layer_keys)` through the
scan and reconstructed keys inside with `jax.random.wrap_key_data(lk)` /
`jax.random.fold_in(...)`; it was simplified to the typed-key version above ("typed key arrays scan
fine directly").

## Benchmark findings (from the transcript, not reproduced here)

- MFU denominator: `PEAK_BF16_TFLOPS = 147.2` (dense BF16, derived from the card's 1178 FP4-sparse
  AI TOPS spec and confirmed against the NVIDIA architecture whitepaper).
- Model validated: loss ≈ log(vocab) at init, finite grads, and cuDNN flash attention matched the
  manual XLA attention path to bf16 tolerance.
- **37% MFU** on the medium config with remat + a bigger batch; **40.5% MFU** after a `dot_general`
  precision ("dots policy") change. Session was investigating power-throttling and a wider model for
  better tensor-core utilization when it ended.

## Original task constraints (carry forward if rebuilding)

Do not `git push`. No code comments. Human-looking naming/style.
