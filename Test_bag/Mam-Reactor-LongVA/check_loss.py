import torch
from trajectory import PairedFRD
from tslearn.metrics import dtw

torch.manual_seed(1)
x = torch.randn(2, 3, 48, 25, requires_grad=True)
y = torch.randn(2, 1, 48, 25)
cost = PairedFRD.apply(x, y)
ref = torch.tensor(
    [
        [
            sum(
                dtw(z[:, a:b].detach().numpy(), r[0, :, a:b].numpy()) * w
                for a, b, w in [(0, 15, 1 / 15), (15, 17, 1), (17, 25, 1 / 8)]
            )
            for z in xx
        ]
        for xx, r in zip(x, y)
    ],
    dtype=torch.float32,
)
print("max cost error", float((ref - cost).abs().max()))
torch.testing.assert_close(ref, cost, atol=1e-5, rtol=0)
cost.sum().backward()
for a in (3, 16, 23):
    dx = torch.zeros_like(x)
    dx[1, 2, 20, a] = 0.003
    fd = (PairedFRD.apply(x + dx, y) - PairedFRD.apply(x - dx, y))[1, 2] / 0.006
    print(a, float(fd), float(x.grad[1, 2, 20, a]))
    assert abs(fd - x.grad[1, 2, 20, a]) < 0.001
