import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp

from model import (
    AttentionHeadConfig,
    CategoricalCrossEntropy,
    FeedForward,
    LayerNorm,
    MultiAttentionHead,
    SelfAttentionHead,
    Transformer,
    TransformerBlock,
)
from optim import adam_init, adam_update

PEAK_BF16_TFLOPS = 147.2

SIZES = {
    "small": dict(num_blocks=6, num_heads=6, n_embd=384),
    "medium": dict(num_blocks=12, num_heads=12, n_embd=768),
    "large": dict(num_blocks=24, num_heads=16, n_embd=1024),
}


def make_model(config):
    heads = MultiAttentionHead(
        config=config,
        head=SelfAttentionHead(config=config),
    )
    ff = FeedForward(config=config)
    ln = LayerNorm(channels=config.n_embd)
    block = TransformerBlock(config=config, ff=ff, ln=ln, head=heads)
    return Transformer(
        config=config,
        block=block,
        ln=ln,
        loss=CategoricalCrossEntropy(),
    )


def param_count(params):
    return sum(p.size for p in jax.tree.leaves(params))


def flops_per_token(config, params):
    n = param_count(params) - params["pos_embd"].size
    return 6 * n + 12 * config.num_blocks * config.context_size * config.n_embd


def measure_matmul_peak(n=8192, iters=30):
    a = jax.random.normal(jax.random.key(0), (n, n), jnp.bfloat16)
    b = jax.random.normal(jax.random.key(1), (n, n), jnp.bfloat16)
    matmul = jax.jit(lambda x, y: x @ y)
    matmul(a, b).block_until_ready()

    start = time.perf_counter()
    for _ in range(iters):
        out = matmul(a, b)
    out.block_until_ready()

    seconds = (time.perf_counter() - start) / iters
    return 2 * n**3 / seconds / 1e12


def bench_config(config, batch_size, warmup=5, iters=30):
    key = jax.random.key(0)
    model = make_model(config)
    params = model.init(key)
    opt = adam_init(params)
    value_and_grad = jax.value_and_grad(model.apply)

    @partial(jax.jit, donate_argnames=("params", "opt"))
    def step(params, opt, x, y, step_key):
        loss, grads = value_and_grad(params, x, y, step_key)
        params, opt = adam_update(params, grads, opt, 1e-3)
        return params, opt, loss

    x = jax.random.randint(
        key,
        (batch_size, config.context_size),
        0,
        config.vocab_size,
    )
    y = jax.random.randint(
        key,
        (batch_size, config.context_size),
        0,
        config.vocab_size,
    )
    x = jax.nn.one_hot(x, config.vocab_size, dtype=jnp.bfloat16)
    y = jax.nn.one_hot(y, config.vocab_size, dtype=jnp.bfloat16)

    for _ in range(warmup):
        key, step_key = jax.random.split(key)
        params, opt, loss = step(params, opt, x, y, step_key)
    loss.block_until_ready()

    start = time.perf_counter()
    for _ in range(iters):
        key, step_key = jax.random.split(key)
        params, opt, loss = step(params, opt, x, y, step_key)
    loss.block_until_ready()

    seconds = (time.perf_counter() - start) / iters
    tokens = batch_size * config.context_size
    tflops = flops_per_token(config, params) * tokens / seconds / 1e12
    return {
        "params_m": param_count(params) / 1e6,
        "ms": seconds * 1e3,
        "tok_s": tokens / seconds,
        "tflops": tflops,
        "mfu": tflops / PEAK_BF16_TFLOPS,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=[*SIZES, "all"], default="all")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--ctx", type=int, default=1024)
    parser.add_argument("--vocab", type=int, default=65)
    parser.add_argument("--no-fused-attention", action="store_true")
    parser.add_argument("--remat", action="store_true")
    args = parser.parse_args()

    print(f"device: {jax.devices()[0].device_kind}")
    matmul = measure_matmul_peak()
    print(
        f"sustained bf16 matmul: {matmul:.1f} TFLOPS "
        f"({100 * matmul / PEAK_BF16_TFLOPS:.0f}% of "
        f"{PEAK_BF16_TFLOPS} theoretical)\n"
    )

    batches = {"small": 64, "medium": 24, "large": 12}
    names = SIZES if args.size == "all" else [args.size]
    header = (
        f"{'size':<8}{'params':>9}{'batch':>7}{'ctx':>6}"
        f"{'ms/step':>9}{'tok/s':>10}{'TFLOPS':>8}{'MFU':>7}"
    )
    print(header)
    print("-" * len(header))

    for name in names:
        size = SIZES[name]
        config = AttentionHeadConfig(
            context_size=args.ctx,
            vocab_size=args.vocab,
            n_embd=size["n_embd"],
            num_blocks=size["num_blocks"],
            num_heads=size["num_heads"],
            head_size=size["n_embd"] // size["num_heads"],
            channels=size["n_embd"],
            dropout_rate=0.0,
            fused_attention=not args.no_fused_attention,
            remat=args.remat,
        )
        batch_size = args.batch or batches[name]
        result = bench_config(config, batch_size)
        print(
            f"{name:<8}{result['params_m']:>8.1f}M{batch_size:>7}{args.ctx:>6}"
            f"{result['ms']:>9.1f}{result['tok_s']:>10.0f}"
            f"{result['tflops']:>8.1f}{result['mfu']:>6.1%}"
        )


if __name__ == "__main__":
    main()
