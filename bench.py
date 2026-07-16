import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp

from model import GPTConfig, init_params, loss_fn, param_count, flops_per_token
from optim import adam_init, adam_update

PEAK_BF16_TFLOPS = 147.2

SIZES = {
    "small": dict(n_layer=6, n_head=6, n_embd=384),
    "medium": dict(n_layer=12, n_head=12, n_embd=768),
    "large": dict(n_layer=24, n_head=16, n_embd=1024),
}


def measure_matmul_peak(n=8192, iters=30) -> float:
    a = jax.random.normal(jax.random.key(0), (n, n), jnp.bfloat16)
    b = jax.random.normal(jax.random.key(1), (n, n), jnp.bfloat16)
    f = jax.jit(lambda a, b: a @ b)
    f(a, b).block_until_ready()
    st = time.perf_counter()
    for _ in range(iters):
        out = f(a, b)
    out.block_until_ready()
    dt = (time.perf_counter() - st) / iters
    return 2 * n**3 / dt / 1e12


def bench_config(cfg: GPTConfig, batch_size: int, warmup=5, iters=30) -> dict:
    key = jax.random.key(0)
    params = init_params(cfg, key)
    opt = adam_init(params)

    @partial(jax.jit, donate_argnames=("params", "opt"))
    def step(params, opt, x, y):
        loss, grads = jax.value_and_grad(partial(loss_fn, cfg))(params, x, y)
        params, opt = adam_update(params, grads, opt, 1e-3)
        return params, opt, loss

    x = jax.random.randint(key, (batch_size, cfg.context_size), 0, cfg.vocab_size)
    y = jax.random.randint(key, (batch_size, cfg.context_size), 0, cfg.vocab_size)
    for _ in range(warmup):
        params, opt, loss = step(params, opt, x, y)
    loss.block_until_ready()
    st = time.perf_counter()
    for _ in range(iters):
        params, opt, loss = step(params, opt, x, y)
    loss.block_until_ready()
    dt = (time.perf_counter() - st) / iters
    tokens = batch_size * cfg.context_size
    tflops = flops_per_token(cfg, params, cfg.context_size) * tokens / dt / 1e12
    return {
        "params_m": param_count(params) / 1e6,
        "ms": dt * 1e3,
        "tok_s": tokens / dt,
        "tflops": tflops,
        "mfu": tflops / PEAK_BF16_TFLOPS,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=[*SIZES, "all"], default="all")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=65)
    ap.add_argument("--no-fused-attn", action="store_true")
    ap.add_argument("--remat", action="store_true")
    args = ap.parse_args()
    print(f"device: {jax.devices()[0].device_kind}")
    matmul = measure_matmul_peak()
    print(
        f"sustained bf16 matmul: {matmul:.1f} TFLOPS "
        f"({100 * matmul / PEAK_BF16_TFLOPS:.0f}% of {PEAK_BF16_TFLOPS} theoretical)\n"
    )
    default_batches = {"small": 64, "medium": 24, "large": 12}
    names = list(SIZES) if args.size == "all" else [args.size]
    header = f"{'size':<8}{'params':>9}{'batch':>7}{'ctx':>6}{'ms/step':>9}{'tok/s':>10}{'TFLOPS':>8}{'MFU':>7}"
    print(header)
    print("-" * len(header))
    for name in names:
        cfg = GPTConfig(
            vocab_size=args.vocab,
            context_size=args.ctx,
            fused_attn=not args.no_fused_attn,
            remat=args.remat,
            **SIZES[name],
        )
        bs = args.batch or default_batches[name]
        r = bench_config(cfg, bs)
        print(
            f"{name:<8}{r['params_m']:>8.1f}M{bs:>7}{args.ctx:>6}"
            f"{r['ms']:>9.1f}{r['tok_s']:>10.0f}{r['tflops']:>8.1f}{r['mfu']:>6.1%}"
        )


if __name__ == "__main__":
    main()
