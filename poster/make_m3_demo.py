"""Model 3 demo: optimal yaw offsets vs wind direction (Kelmarsh, 8 m/s, TI 8 %), steering-only mode. Saves an .npz for plotting."""
import sys, numpy as np, torch
sys.path.insert(0, ".")
from lpw.farm import build_state
from lpw.engine import FarmEngine
farm = "kelmarsh"; sk = build_state(farm); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
eng = FarmEngine(farm, sk, dev); eng.yaw_power = "cos"
T = lambda v: torch.tensor(np.asarray(v, np.float32), device=dev)
wd = np.arange(0, 360, 1.0); B = len(wd)
u, ti, tp = T(np.full(B, 8.0)), T(np.full(B, 0.08)), T(np.full(B, 10.0))
cal = T(np.tile([0, 1, 0, 1], (B, 1))); e5 = T(np.tile([100000, 80, 11, 0.2, 5, 1.225], (B, 1)))
z = torch.zeros(B, eng.N, device=dev, requires_grad=True); opt = torch.optim.Adam([z], lr=0.15)
for _ in range(120):
    g = 20 * torch.tanh(z); p = eng.power(u, T(wd), ti, tp, cal, e5, g).sum(1)
    loss = -(p - 0.02 * (g ** 2).sum(1)).sum(); opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    g = 20 * torch.tanh(z); p1 = eng.power(u, T(wd), ti, tp, cal, e5, g).sum(1); p0 = eng.power(u, T(wd), ti, tp, cal, e5, g * 0).sum(1)
turb = [int(t) for t in sk["turbines"]]
np.savez("poster/m3_demo_kelmarsh.npz", wd=wd, gain=(100 * (p1 / p0 - 1)).cpu().numpy(), yaw=g.cpu().numpy(), p0=p0.cpu().numpy(), turb=np.array(turb))
print("turbines", turb, "max gain %.2f%% at %d deg" % ((100 * (p1 / p0 - 1)).max().item(), wd[(p1 / p0).argmax().item()]))
