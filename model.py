import jax
import jax.numpy as jnp
from dataclasses import dataclass


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    context_size: int
    n_layer: int
    n_head: int
    n_embd: int
    dropout: float = 0.0
    fused_attn: bool = True
    remat: bool = False


def init_params(cfg: GPTConfig, key) -> dict:
    k_tok, k_pos, k_blocks = jax.random.split(key, 3)
    d = cfg.n_embd

    def dense(k, fan_in, fan_out):
        return jax.random.normal(k, (fan_in, fan_out)) * jnp.sqrt(
            2.0 / (fan_in + fan_out)
        )

    def init_block(k):
        k1, k2, k3, k4 = jax.random.split(k, 4)
        return {
            "ln1": jnp.ones(d),
            "qkv": dense(k1, d, 3 * d),
            "attn_out": dense(k2, d, d) / jnp.sqrt(2 * cfg.n_layer),
            "ln2": jnp.ones(d),
            "fc": dense(k3, d, 4 * d),
            "fc_out": dense(k4, 4 * d, d) / jnp.sqrt(2 * cfg.n_layer),
        }

    block_keys = jax.random.split(k_blocks, cfg.n_layer)
    return {
        "tok_embd": jax.random.normal(k_tok, (cfg.vocab_size, d)) * 0.02,
        "pos_embd": jax.random.normal(k_pos, (cfg.context_size, d)) * 0.02,
        "blocks": jax.vmap(init_block)(block_keys),
        "ln_f": jnp.ones(d),
    }


def rmsnorm(x, gamma):
    x32 = x.astype(jnp.float32)
    scale = jax.lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + 1e-6)
    return (x32 * scale * gamma).astype(x.dtype)


def attention(cfg: GPTConfig, blk, x):
    B, T, C = x.shape
    hd = C // cfg.n_head
    qkv = x @ blk["qkv"].astype(x.dtype)
    q, k, v = jnp.split(qkv, 3, axis=-1)
    q = q.reshape(B, T, cfg.n_head, hd)
    k = k.reshape(B, T, cfg.n_head, hd)
    v = v.reshape(B, T, cfg.n_head, hd)
    if cfg.fused_attn:
        y = jax.nn.dot_product_attention(
            q, k, v, is_causal=True, implementation="cudnn"
        )
    else:
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
        att = (q @ k.mT).astype(jnp.float32) / jnp.sqrt(hd)
        causal = jnp.tril(jnp.ones((T, T), bool))
        att = jnp.where(causal, att, -jnp.inf)
        att = jax.nn.softmax(att, axis=-1).astype(x.dtype)
        y = (att @ v).transpose(0, 2, 1, 3)
    y = y.reshape(B, T, C)
    return y @ blk["attn_out"].astype(x.dtype)


def mlp(blk, x):
    h = jax.nn.gelu(x @ blk["fc"].astype(x.dtype))
    return h @ blk["fc_out"].astype(x.dtype)


def dropout(x, rate, key):
    keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
    return jnp.where(keep, x / (1.0 - rate), 0.0).astype(x.dtype)


def forward(cfg: GPTConfig, params, tokens, key=None) -> jax.Array:
    B, T = tokens.shape
    x = params["tok_embd"][tokens] + params["pos_embd"][:T]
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
            x = x + dropout(
                attention(cfg, blk, rmsnorm(x, blk["ln1"])), cfg.dropout, k1
            )
            x = x + dropout(mlp(blk, rmsnorm(x, blk["ln2"])), cfg.dropout, k2)
            return x, None

        if cfg.remat:
            block_step = jax.checkpoint(block_step)
        x, _ = jax.lax.scan(block_step, x, (params["blocks"], layer_keys))
    else:

        def block_step(x, blk):
            x = x + attention(cfg, blk, rmsnorm(x, blk["ln1"]))
            x = x + mlp(blk, rmsnorm(x, blk["ln2"]))
            return x, None

        if cfg.remat:
            block_step = jax.checkpoint(block_step)
        x, _ = jax.lax.scan(block_step, x, params["blocks"])
    x = rmsnorm(x, params["ln_f"])
    return x @ params["tok_embd"].T.astype(x.dtype)


def loss_fn(cfg: GPTConfig, params, tokens, targets, key=None) -> jax.Array:
    logits = forward(cfg, params, tokens, key).astype(jnp.float32)
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, targets[..., None], axis=-1)
    return nll.mean()


def param_count(params) -> int:
    return sum(p.size for p in jax.tree.leaves(params))


def flops_per_token(cfg: GPTConfig, params, seqlen: int) -> float:
    n = param_count(params) - params["pos_embd"].size
    return 6 * n + 12 * cfg.n_layer * seqlen * cfg.n_embd
