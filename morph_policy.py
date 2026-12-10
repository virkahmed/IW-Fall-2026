"""The skeleton-conditioned policy: a transformer over joint tokens.

  input   (B, J, TOKEN_DIM) tokens, a mask of real joints, and the tree distance between joints
  policy  one 3-number action per joint (its three hinge targets, as corrections to the reference)
  value   attention-pooled over joints -> one number

Tree distance enters every attention layer as a learned bias per head (joints 1 apart, 2 apart, ...),
so the network knows how the skeleton is connected without any fixed joint order.
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
from morph_env import NBUCKET


class Block(nn.Module):
    d: int
    heads: int

    @nn.compact
    def __call__(self, h, bias, mask):
        B, J, _ = h.shape
        dh = self.d // self.heads
        x = nn.LayerNorm()(h)
        qkv = nn.Dense(3 * self.d)(x).reshape(B, J, 3, self.heads, dh)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        att = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(dh) + bias
        att = jnp.where(mask[:, None, None, :], att, -1e9)
        att = jax.nn.softmax(att, -1)
        o = jnp.einsum("bhqk,bkhd->bqhd", att, v).reshape(B, J, self.d)
        h = h + nn.Dense(self.d)(o)
        x = nn.LayerNorm()(h)
        return h + nn.Dense(self.d)(nn.gelu(nn.Dense(2 * self.d)(x)))


class MorphNet(nn.Module):
    d: int = 128
    layers: int = 3
    heads: int = 4
    value: bool = False

    @nn.compact
    def __call__(self, x, mask, dist):
        h = nn.Dense(self.d)(x)
        bias = nn.Embed(NBUCKET + 1, self.heads)(dist).transpose(0, 3, 1, 2)     # (B, H, J, J)
        for _ in range(self.layers):
            h = Block(self.d, self.heads)(h, bias, mask)
        h = nn.LayerNorm()(h)
        if self.value:
            w = jnp.where(mask, nn.Dense(1)(h)[..., 0], -1e9)
            pooled = jnp.einsum("bj,bjd->bd", jax.nn.softmax(w, -1), h)
            return nn.Dense(1)(nn.gelu(nn.Dense(256)(pooled)))[:, 0]
        return nn.Dense(3, kernel_init=nn.initializers.normal(0.01))(h)          # (B, J, 3)
