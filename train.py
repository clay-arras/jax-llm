import os
import pickle
import time
from dataclasses import replace
from functools import partial

import jax
import jax.numpy as jnp

from model import (
    AttentionHeadConfig,
    MultiAttentionHead,
    SelfAttentionHead,
    FeedForward,
    LayerNorm,
    TransformerBlock,
    Transformer,
    CategoricalCrossEntropy,
)
from optim import adam_init, adam_update

with open("data/data_small.txt", "r", encoding="utf-8") as f:
    raw = f.read()
tok_to_char = list(sorted((set(raw))))
char_to_tok = {v: i for i, v in enumerate(tok_to_char)}
vocab_size = len(tok_to_char)
tok_data = jnp.array([char_to_tok[k] for k in raw])
split = int(0.9 * len(tok_data))
train_data = tok_data[:split]
val_data = tok_data[split:]

config = AttentionHeadConfig(
    context_size=256,
    num_blocks=6,
    vocab_size=vocab_size,
    n_embd=384,
    num_heads=6,
    head_size=64,
    channels=384,
    dropout_rate=0.1,
)
B, T = 64, config.context_size  # T == context_size for training
epochs = 1501
learning_rate = 1e-3
eval_every = 250


slice = lambda data, st, sz: jax.lax.dynamic_slice(data, (st,), (sz,))
pslice = jax.vmap(slice, in_axes=(None, 0, None))


def get_batch(key, data):
    cuts = jax.random.randint(key, (B), 0, len(data) - config.context_size - 1)
    X = pslice(data, cuts, config.context_size)
    X = jax.nn.one_hot(X, num_classes=config.vocab_size)

    y = pslice(data, cuts + 1, config.context_size)
    y = jax.nn.one_hot(y, num_classes=config.vocab_size)
    return X, y


def make_model(model_config):
    heads = MultiAttentionHead(
        config=model_config,
        head=SelfAttentionHead(config=model_config),
    )
    ff = FeedForward(config=model_config)
    ln = LayerNorm(channels=model_config.n_embd)
    block = TransformerBlock(config=model_config, ff=ff, ln=ln, head=heads)
    return Transformer(
        config=model_config,
        block=block,
        ln=ln,
        loss=CategoricalCrossEntropy(),
    )


def estimate_val_loss(model, params, key, iters=5):
    losses = []
    for i in range(iters):
        batch_key, model_key = jax.random.split(jax.random.fold_in(key, i))
        X, y = get_batch(batch_key, val_data)
        losses.append(model.apply(params, X, y, model_key))
    return jnp.mean(jnp.stack(losses))


def main() -> None:
    key = jax.random.PRNGKey(42)
    gpt = make_model(config)
    eval_gpt = make_model(replace(config, dropout_rate=0.0))

    params = gpt.init(key)
    opt = adam_init(params)
    grad_apply = jax.value_and_grad(gpt.apply)

    @partial(jax.jit, donate_argnames=("params", "opt"))
    def train_step(params, opt, X, y, step_key):
        loss, grad = grad_apply(params, X, y, step_key)
        params, opt = adam_update(params, grad, opt, learning_rate)
        return params, opt, loss

    os.makedirs("ckpt", exist_ok=True)
    train_start = time.perf_counter()
    last_it = 0
    last_time = train_start

    for it in range(epochs):
        key, batch_key, model_key = jax.random.split(key, num=3)
        X, y = get_batch(batch_key, train_data)
        params, opt, loss = train_step(params, opt, X, y, model_key)

        if it % eval_every == 0 or it == epochs - 1:
            loss.block_until_ready()
            now = time.perf_counter()
            seconds = (now - last_time) / max(it - last_it, 1)
            tokens_per_second = B * T / seconds

            print(
                f"step {it:4d}  train {float(loss):.4f}  "
                f"{seconds * 1e3:.1f} ms/step  {tokens_per_second / 1e3:.0f}k tok/s"
            )
            last_it = it
            last_time = time.perf_counter()

    elapsed = time.perf_counter() - train_start
    val_loss = estimate_val_loss(eval_gpt, params, key)
    val_loss.block_until_ready()
    val_bpc = float(val_loss / jnp.log(2))

    with open(f"ckpt/model-{epochs - 1}.pickle", "wb") as file:
        pickle.dump(jax.device_get(params), file)

    print(f"validation: {val_bpc:.3f} bpc")
    print(f"finished training in {elapsed / 60:.2f} minutes")


if __name__ == "__main__":
    main()
