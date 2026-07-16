import argparse
import pickle
from functools import partial

import jax
import jax.numpy as jnp

from model import forward


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/model.pickle")
    ap.add_argument("--prompt", default="\n")
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with open(args.ckpt, "rb") as f:
        ckpt = pickle.load(f)
    params, config, chars = ckpt["params"], ckpt["config"], ckpt["chars"]
    char_to_tok = {c: i for i, c in enumerate(chars)}
    T = config.context_size
    apply = jax.jit(partial(forward, config))

    @jax.jit
    def pick(logits, key):
        return jax.random.categorical(key, logits / args.temperature)

    buf = jnp.zeros((1, T), jnp.int32)
    prompt = [char_to_tok[c] for c in args.prompt]
    for i, t in enumerate(prompt):
        buf = buf.at[0, i].set(t)
    pos = len(prompt)
    key = jax.random.key(args.seed)
    out = list(args.prompt)
    for _ in range(args.tokens):
        logits = apply(params, buf)[0, pos - 1]
        key, sub = jax.random.split(key)
        tok = pick(logits, sub)
        out.append(chars[int(tok)])
        if pos == T:
            buf = jnp.roll(buf, -1, axis=1)
            pos -= 1
        buf = buf.at[0, pos].set(tok)
        pos += 1
    print("".join(out))


if __name__ == "__main__":
    main()
