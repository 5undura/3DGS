"""Windows 용 flashinfer 대체 (LingBot-Map 2.0 이 쓰는 한 가지만, 순수 PyTorch).

LingBot-Map 2.0 은 `lingbot_map2/layers/flashinfer_cache.py` 에서
`BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")` 의
plan(...) / run(q, paged_kv_cache) 만 씀 (질의 1묶음, causal=False, RoPE 없음).
flashinfer 는 Linux 전용이라 Windows 에서는 이 폴더를 PYTHONPATH 앞에 두면 같은 계산을
페이지 모아 붙이기 + F.scaled_dot_product_attention 으로 함 (느리지만 결과는 같아야 함).
"""
import math

import torch
import torch.nn.functional as F

__version__ = "0.0-shim"


class BatchPrefillWithPagedKVCacheWrapper:
    def __init__(self, workspace=None, kv_layout="NHD", backend=None, **_):
        if kv_layout != "NHD":
            raise NotImplementedError("shim: NHD 만")
        self._plan = None

    def plan(self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
             num_qo_heads, num_kv_heads, head_dim, page_size, causal=False,
             pos_encoding_mode="NONE", sm_scale=None, **_):
        if causal or pos_encoding_mode not in ("NONE", None):
            raise NotImplementedError("shim: causal=False, pos_encoding NONE 만")
        if len(qo_indptr) != 2 or len(paged_kv_indptr) != 2:
            raise NotImplementedError("shim: 질의 1묶음만")
        n_pages = int(paged_kv_indptr[1] - paged_kv_indptr[0])
        last = int(paged_kv_last_page_len[0])
        self._plan = dict(
            pages=paged_kv_indices[int(paged_kv_indptr[0]):int(paged_kv_indptr[1])].long(),
            n_tok=(n_pages - 1) * int(page_size) + last,
            group=int(num_qo_heads) // int(num_kv_heads),
            scale=sm_scale if sm_scale is not None else 1.0 / math.sqrt(int(head_dim)),
        )

    def run(self, q, paged_kv_cache):
        """q [Nq, Hq, D], paged_kv_cache [pages, 2, page_size, Hkv, D] -> [Nq, Hq, D]"""
        p = self._plan
        kv = paged_kv_cache.index_select(0, p["pages"].to(paged_kv_cache.device))   # [n, 2, P, H, D]
        k = kv[:, 0].reshape(-1, *kv.shape[-2:])[: p["n_tok"]]                       # [T, H, D]
        v = kv[:, 1].reshape(-1, *kv.shape[-2:])[: p["n_tok"]]
        if p["group"] > 1:
            k = k.repeat_interleave(p["group"], dim=1)
            v = v.repeat_interleave(p["group"], dim=1)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
            scale=p["scale"])
        return out[0].transpose(0, 1).contiguous()
