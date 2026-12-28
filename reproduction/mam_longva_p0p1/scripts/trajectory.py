from pathlib import Path
import ctypes as ct
import torch

lib = ct.CDLL(str(Path(__file__).with_name("train_dtw.so")))
lib.paired.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3
lib.paired.restype = None


class PairedFRD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, gt):
        b, q, n, d = pred.shape
        assert (
            d == 25
            and gt.shape == (b, 1, n, d)
            and pred.dtype == gt.dtype == torch.float32
        )
        x = pred.contiguous().cpu()
        y = gt.contiguous().cpu()
        grad = torch.zeros_like(x)
        cost = torch.empty(b, q)
        lib.paired(*(a.data_ptr() for a in (x, y, grad, cost)), b * q, n, q)
        ctx.save_for_backward(grad.to(pred.device))
        return cost.to(pred.device)

    @staticmethod
    def backward(ctx, delta):
        return ctx.saved_tensors[0] * delta[..., None, None], None


def trajectory_loss(pred, y, lengths):
    n = pred.size(-2)
    weight = torch.where(lengths > 1500, 2.0, 1.0)
    frd = PairedFRD.apply(pred, y).mean(1) / n**0.5
    err = (pred[..., 15:17] - y[..., 15:17]).unflatten(-2, (32, n // 32))
    trend = err.mean(-2).square().mean((1, 2, 3))
    return (weight * (0.3 * frd + 0.5 * trend)).mean()
