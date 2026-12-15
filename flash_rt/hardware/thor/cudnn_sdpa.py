"""cuDNN scaled-dot-product attention for the Pi0.5 Thor Vision (SigLIP) site.

Opt-in alternative to FA4 for the vision self-attention. Uses the cuDNN
frontend graph API (python module ``cudnn``, shipped in the NGC PyTorch
image). Q/K/V are strided views of the pipeline's interleaved QKV buffer and
the output is written straight into the pipeline's attention-output buffer,
so the call is a drop-in for the FA4 dispatch in ``ThorFlashAttnBackend``.

Outputs are not bit-identical to FA4 (different accumulation order).
"""
from __future__ import annotations

import math

_handle = None
_plans: dict = {}


def _get_handle(stream: int):
    import cudnn

    global _handle
    if _handle is None:
        _handle = cudnn.create_handle()
    cudnn.set_stream(handle=_handle, stream=int(stream))
    return _handle


class VisionSdpa:
    """One built execution plan for a fixed (nv, S, NH, HD, token stride)."""

    def __init__(self, nv: int, S: int, NH: int, HD: int, tok_stride: int):
        import cudnn
        import torch

        half, flt = cudnn.data_type.HALF, cudnn.data_type.FLOAT
        g = cudnn.pygraph(
            io_data_type=half, intermediate_data_type=flt,
            compute_data_type=flt,
            handle=_get_handle(torch.cuda.current_stream().cuda_stream))
        dims = [nv, NH, S, HD]
        # (b, h, s, d) strides, in elements, of a (b, s, [q|k|v,] h, d) buffer.
        in_strides = [S * tok_stride, HD, tok_stride, 1]
        out_strides = [S * NH * HD, HD, NH * HD, 1]
        self.q = g.tensor(name="q", dim=dims, stride=in_strides, data_type=half)
        self.k = g.tensor(name="k", dim=dims, stride=in_strides, data_type=half)
        self.v = g.tensor(name="v", dim=dims, stride=in_strides, data_type=half)
        o, _ = g.sdpa(name="sdpa", q=self.q, k=self.k, v=self.v,
                      generate_stats=False,
                      attn_scale=1.0 / math.sqrt(HD), use_causal_mask=False)
        o.set_output(True).set_dim(dims).set_stride(out_strides)
        o.set_data_type(half)
        self.o = o
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        g.check_support()
        g.build_plans()
        self.graph = g
        self.workspace = torch.empty(
            max(int(g.get_workspace_size()), 1), device="cuda",
            dtype=torch.uint8)

    def __call__(self, q_ptr: int, k_ptr: int, v_ptr: int, o_ptr: int,
                 stream: int) -> None:
        self.graph.execute(
            {self.q: q_ptr, self.k: k_ptr, self.v: v_ptr, self.o: o_ptr},
            self.workspace, handle=_get_handle(stream))


def vision_sdpa(nv: int, S: int, NH: int, HD: int, tok_stride: int) -> VisionSdpa:
    """Return the cached plan for this shape, building it on first use.

    Build plans before any CUDA graph capture: plan construction allocates
    and must not be recorded.
    """
    key = (int(nv), int(S), int(NH), int(HD), int(tok_stride))
    plan = _plans.get(key)
    if plan is None:
        plan = _plans[key] = VisionSdpa(*key)
    return plan
