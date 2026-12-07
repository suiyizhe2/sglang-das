"""Experimental HCU exact ragged Top2048; enabled only in isolated P0 tests.

The coarse histogram is an acceleration structure, not approximate selection.
Rows whose bounded candidate buffer or threshold classification is insufficient
run the established LightOP exact implementation. No host tensor reads.
"""
import logging
import os
import json
import socket
from functools import lru_cache
from pathlib import Path

import torch
from lightop import fast_topk_transform_ragged_fused

logger = logging.getLogger(__name__)


@lru_cache(None)
def _module():
    from sglang.kernels.jit.utils import load_jit
    return load_jit(
        "hcu_exact_ragged_topk_hybrid_v2",
        cuda_files=[str(Path(__file__).with_name("_hcu_topk") / "topk_v2_hybrid.cuh")],
        cuda_wrappers=[("transform", "TopKKernel::transform_ragged")],
    )


_logged = False
_verify_left = int(os.getenv("SGLANG_HCU_EXACT_TOPK_VERIFY_CALLS", "0"))
_verified = 0
_verified_shapes = set()


def exact_topk_hybrid(scores, lengths, offsets, row_starts, topk=2048):
    with torch.profiler.record_function("hcu_exact_topk_hybrid"):
        return _exact_topk_hybrid(scores, lengths, offsets, row_starts, topk)


def _exact_topk_hybrid(scores, lengths, offsets, row_starts, topk=2048):
    global _logged, _verify_left, _verified
    if not (
        topk == 2048 and scores.dtype == torch.float32
        and scores.is_cuda and scores.ndim == 2 and scores.shape[1] >= 4096
        and scores.stride(1) == 1 and scores.stride(0) % 4 == 0
        and lengths.dtype == offsets.dtype == torch.int32
        and lengths.is_contiguous() and offsets.is_contiguous()
        and (row_starts is None or
             (row_starts.dtype == torch.int32 and row_starts.is_contiguous()))
    ):
        return fast_topk_transform_ragged_fused(
            scores, lengths, offsets, topk, row_starts=row_starts)
    out = torch.empty((scores.shape[0], topk), device=scores.device, dtype=torch.int32)
    if scores.shape[0] == 0:
        return out
    module = _module()
    if not _logged:
        logger.warning("HCU exact TopK hybrid selected: bounded histogram + exact LightOP fallback")
        _logged = True
    module.transform(scores, lengths, row_starts, offsets, out)
    fallback_rows = out[:, 0] == -2
    fallback_lengths = torch.where(fallback_rows, lengths, 0)
    fallback = fast_topk_transform_ragged_fused(
        scores, fallback_lengths, offsets, topk, row_starts=row_starts)
    result = torch.where(fallback_rows[:, None], fallback, out)
    if _verify_left > 0 and scores.shape[0] >= 256 and scores.shape[1] >= 65536:
        reference = fast_topk_transform_ragged_fused(
            scores, lengths, offsets, topk, row_starts=row_starts)
        if not torch.equal(result.sort(dim=1).values, reference.sort(dim=1).values):
            raise RuntimeError("HCU exact TopK hybrid selected different real-model indices")
        _verify_left -= 1
        _verified += 1
        _verified_shapes.add(tuple(scores.shape))
        if _verify_left == 0:
            directory = Path(os.environ["SGLANG_HCU_EXACT_TOPK_VERIFY_DIR"])
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"{socket.gethostname()}_{os.getpid()}.json"
            path.write_text(json.dumps(dict(calls=_verified, shapes=sorted(_verified_shapes), exact_index_sets=True)))
            logger.warning("HCU exact TopK real-model verification finished: %s calls", _verified)
    return result
