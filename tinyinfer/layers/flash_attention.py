import torch
from tinyinfer.utils.extension import load_extension


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_start_pos: int,
    scale: float,
    is_causal:bool # 是否启用causal mask
) -> torch.Tensor:
    if q.device.type != "cuda":
        raise ValueError("FlashAttention requires CUDA tensors")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    return load_extension().flash_attention_forward( # 调用由注册flash_attention_bind.cpp注册的函数名
        q,
        k,
        v,
        query_start_pos,
        scale,
        is_causal
    )




# paged 版本
def flash_attention_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_len: int,
    kvcache_block_size: int,
    scale: float,
    is_causal: bool = True,
) -> torch.Tensor:
    if q.device.type != "cuda":
        raise ValueError("Paged FlashAttention requires CUDA tensors")

    q = q.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()
    block_table = block_table.contiguous()

    return load_extension().flash_attention_paged_forward(
        q,
        k_cache,
        v_cache,
        block_table,
        context_len,
        kvcache_block_size,
        scale,
        is_causal
    )

