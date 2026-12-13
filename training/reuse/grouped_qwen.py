"""Compare launch grouping and attention preparation with the same Qwen weights."""
from .projection_group import projected
from .tree import TreeQwen


class GroupedQwen(TreeQwen):
    """Use one launch for related projections, preserving their reduction order."""

    def project_attention(self, norm, attn):
        return projected(norm, attn.q_proj, attn.k_proj, attn.v_proj)

    def gate_up(self, z, mlp):
        return projected(z, mlp.gate_proj, mlp.up_proj)


class CacheQwen(TreeQwen):
    """Round each BF16 product separately and write K and V to the physical slots."""

    def attention_input(self, i, a, norm, cos, sin, slots, rms, observe):
        from .rotate_cache import cache
        if not self.uniform_norm or observe is not None:
            raise ValueError("Fused attention requires fixed RMS arithmetic and no intermediate trace")
        q, k, v = self.project_attention(norm, a)
        if v is None:
            v = self.linear(norm, a.v_proj)
        return cache(q, k, v, a, cos, sin, slots, *self.bank[i])


class FusedQwen(CacheQwen, GroupedQwen):
    """Combine the cache write from CacheQwen with GroupedQwen's projections."""
