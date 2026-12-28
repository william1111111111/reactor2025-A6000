"""Multi-scale inference with the frozen A0 student. No reference inputs."""

import torch
from torch.nn import functional as F

import forward as fw


def resize(stream, length, mode="linear"):
    opts = {"align_corners": True} if mode == "linear" else {}
    x = stream.reshape(-1, stream.shape[-2], stream.shape[-1]).transpose(1, 2)
    y = F.interpolate(x, size=length, mode=mode, **opts)
    return y.transpose(1, 2).reshape(*stream.shape[:-2], length, stream.shape[-1])


@torch.inference_mode()
def branches(student, inputs, scales):
    model, metadata = student
    norm = metadata["normalization"]
    streams = fw.prepare_conditions(*inputs, norm["mean"], norm["std"])
    n = len(streams[0])
    result = {}
    for scale in scales:
        if scale == "local" or n <= fw.WINDOW:
            result[scale] = fw.predict_sequence(model, streams)
            continue
        length = {"global": 750, "avg": 750, "half": max(750, n // 2), "quarter": max(750, n // 4)}[
            scale
        ]
        mode = "area" if scale == "avg" else "linear"
        compressed = [resize(t, length, mode) for t in streams]
        result[scale] = resize(fw.predict_sequence(model, compressed), n)
    return result, streams[1]


