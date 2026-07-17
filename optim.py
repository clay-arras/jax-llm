import jax
import jax.numpy as jnp


def adam_init(params) -> dict:
    zeros = lambda: jax.tree.map(jnp.zeros_like, params)
    return {"m": zeros(), "v": zeros(), "step": jnp.zeros((), jnp.int32)}


def adam_update(params, grads, state, lr, b1=0.9, b2=0.95, eps=1e-8):
    step = state["step"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, state["v"], grads)
    bias1 = 1 - b1**step
    bias2 = 1 - b2**step
    params = jax.tree.map(
        lambda p, m, v: p - lr * (m / bias1) / (jnp.sqrt(v / bias2) + eps),
        params,
        m,
        v,
    )
    return params, {"m": m, "v": v, "step": step}
