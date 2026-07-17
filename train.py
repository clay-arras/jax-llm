import os
import pickle
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from model import GPTConfig, init_params, loss_fn, param_count, flops_per_token
from optim import adam_init, adam_update

with open("data/data_small.txt", "r", encoding="utf-8") as f:
    raw = f.read()
chars = sorted(set(raw))
char_to_tok = {c: i for i, c in enumerate(chars)}
data = np.array([char_to_tok[c] for c in raw], dtype=np.int32)
split = int(0.9 * len(data))
train_data = jnp.array(data[:split])
val_data = jnp.array(data[split:])

config = GPTConfig(
    vocab_size=len(chars),
    context_size=256,
    n_layer=6,
    n_head=6,
    n_embd=384,
    dropout=0.1,
)
batch_size = 64
steps = 1501
learning_rate = 1e-3
eval_every = 250


@partial(jax.jit, static_argnames=("split_len",))
def get_batch(key, data, split_len):
    starts = jax.random.randint(key, (batch_size,), 0, split_len - config.context_size - 1)
    grab = lambda st: jax.lax.dynamic_slice(data, (st,), (config.context_size + 1,))
    chunk = jax.vmap(grab)(starts)
    return chunk[:, :-1], chunk[:, 1:]


@partial(jax.jit, donate_argnames=("params", "opt"))
def train_step(params, opt, x, y, key):
    loss, grads = jax.value_and_grad(partial(loss_fn, config))(params, x, y, key)
    params, opt = adam_update(params, grads, opt, learning_rate)
    return params, opt, loss


@jax.jit
def eval_step(params, x, y):
    return loss_fn(config, params, x, y)


def estimate_val_loss(params, key, iters=20):
    losses = []
    for i in range(iters):
        x, y = get_batch(jax.random.fold_in(key, i), val_data, len(val_data))
        losses.append(eval_step(params, x, y))
    return float(jnp.mean(jnp.stack(losses)))


def main() -> None:
    key = jax.random.key(42)
    params = init_params(config, key)
    opt = adam_init(params)
    print(f"model has {param_count(params) / 1e6:.2f}M params")
    os.makedirs("ckpt", exist_ok=True)
    tokens_per_step = batch_size * config.context_size
    step_flops = flops_per_token(config, params, config.context_size) * tokens_per_step
    train_start = time.perf_counter()
    last_it, last_time = 0, time.perf_counter()
    for it in range(steps):
        key, batch_key, drop_key = jax.random.split(key, 3)
        x, y = get_batch(batch_key, train_data, split)
        params, opt, loss = train_step(params, opt, x, y, drop_key)
        if it % eval_every == 0 or it == steps - 1:
            loss.block_until_ready()
            dt = (time.perf_counter() - last_time) / max(it - last_it, 1)
            val_loss = estimate_val_loss(params, jax.random.fold_in(key, it))
            val_bpc = val_loss / np.log(2)
            tps = tokens_per_step / dt
            print(
                f"step {it:5d}  train {float(loss):.4f}  val {val_bpc:.3f} bpc  "
                f"{dt * 1e3:.1f} ms/step  {tps / 1e3:.0f}k tok/s  "
                f"{step_flops / dt / 1e12:.1f} TFLOPS"
            )
            with open("ckpt/model.pickle", "wb") as f:
                pickle.dump({"params": jax.device_get(params), "config": config, "chars": chars}, f)
            last_it, last_time = it, time.perf_counter()

    print(f"finished in {(time.perf_counter() - train_start) / 60:.2f} minutes")

if __name__ == "__main__":
    main()
