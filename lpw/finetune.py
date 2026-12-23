"""Fine-tune Chronos-2 on both farms (farm-level multivariate groups), select on 2021 validation by the
end-task metric (Pow_UT through the frozen M1 v3), fp32 (GTX 1060 / Pascal has no usable fp16/bf16).

  python -m lpw.finetune --model amazon/chronos-2 --L 512 --covs cal --steps 6000 --tag c2_cal
"""
import os, time, json, argparse, math, copy
import numpy as np, pandas as pd, torch

from .farm import build_state, test_rows, W, MAX_H, HORIZONS
from .models import M1Wrapper
from .evaluate import score
from .c2 import prep_arrays, build_batch, predict_rows, load_chronos2, PRED_LEN

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="amazon/chronos-2")
ap.add_argument("--L", type=int, default=512)
ap.add_argument("--covs", default="cal")
ap.add_argument("--farms", default="penmanshiel,kelmarsh")
ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--groups", type=int, default=4, help="farm-cutoff groups per optimizer step")
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--eval_every", type=int, default=500)
ap.add_argument("--val_cut", type=int, default=250)
ap.add_argument("--train_end_year", type=int, default=2020)
ap.add_argument("--min_ctx_valid", type=float, default=0.6)
ap.add_argument("--min_fut_valid", type=float, default=0.6)
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_hours", type=float, default=100.0)
ap.add_argument("--lossw", default="none", help="none | var | var+pow | var+pow+hor  (task-aware loss weights)")
ap.add_argument("--w_vars", default="3,0.75,0.75,0.5,0.5", help="weights for ws,sin,cos,ti,tp when 'var' in lossw")
ap.add_argument("--init", default=None, help="start from this checkpoint dir instead of --model")
ap.add_argument("--pow_w", type=float, default=0.0, help="weight of the end-task loss: forecasts -> frozen M1 -> power error")
a = ap.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda")
cfg = {"L": a.L, "nwp": "nwp" in a.covs, "era5": "era5" in a.covs}
out_dir = os.path.join(W, "models", f"chronos_ft_{a.tag}"); os.makedirs(out_dir, exist_ok=True)
log_fp = os.path.join(out_dir, "log.jsonl")
print(json.dumps(vars(a)), flush=True)

farms = a.farms.split(",")
S, M1, POOL, VAL = {}, {}, {}, {}
for f in farms:
    s = build_state(f); P = prep_arrays(s); N = P["N"]
    if cfg["nwp"] and not np.isfinite(s["nwp_raw"][:, 0][s["grid"].year <= a.train_end_year]).any():
        print(f"!! {f}: no NWP in the training years -> skipping farm for an NWP run"); continue
    S[f], M1[f] = s, M1Wrapper(f, dev)
    ws_ok = np.isfinite(P["tgt"][:, :N]).mean(1)                       # (T,) share of turbines with ws
    T = len(ws_ok)
    cs = np.concatenate([[0], np.cumsum(ws_ok)])
    g = np.arange(a.L, T - MAX_H - 1)
    ctx_v = (cs[g + 1] - cs[g + 1 - a.L]) / a.L
    fut_v = (cs[g + 1 + MAX_H] - cs[g + 1]) / MAX_H
    ok = (np.asarray(s["grid"].year)[g] <= a.train_end_year) & (ctx_v >= a.min_ctx_valid) & (fut_v >= a.min_fut_valid)
    if cfg["nwp"]:
        nv = np.isfinite(s["nwp_raw"][:, 0])
        ok &= nv[g] & nv[np.minimum(g + MAX_H, T - 1)]
    POOL[f] = g[ok]
    VAL[f] = test_rows(s, n_cutoffs=a.val_cut, seed=123, split="val")
    print(f"[{f}] train cutoffs: {len(POOL[f]):,} | val rows: {len(VAL[f]):,} ({VAL[f].gidx.nunique()} cutoffs)", flush=True)
farms = list(S)

model = load_chronos2(a.init or a.model, dev)


GH3_Z = torch.tensor(np.polynomial.hermite.hermgauss(3)[0] * np.sqrt(2.0), dtype=torch.float32, device=dev)
GH3_W = torch.tensor(np.polynomial.hermite.hermgauss(3)[1] / np.sqrt(np.pi), dtype=torch.float32, device=dev)
QL = list(model.chronos_config.quantiles)
I50, I10, I90 = [int(np.argmin(np.abs(np.array(QL) - x))) for x in (0.5, 0.1, 0.9)]
FARM_AUX = {}
for f in farms:
    s_ = S[f]; m2_ = s_["m2"]
    xye = m2_.groupby("tidx")[["x", "y", "elev"]].first().sort_index().values.astype(np.float32)
    mon = np.asarray(s_["grid"].month, dtype=np.float32)
    FARM_AUX[f] = dict(
        xye=torch.tensor(xye, device=dev),
        msc=np.stack([np.sin(2 * np.pi * mon / 12), np.cos(2 * np.pi * mon / 12)], 1).astype(np.float32),
        tid1=torch.tensor([M1[f].turb_to_idx[int(t)] for t in s_["turbines"]], device=dev))


def m1_power_grad(m1w, ws, sin, cos, tp, ti, hs, hc, xye, msc, tid1, e5):
    """Differentiable M1 v3 mean power (M1 frozen). All 1-D (M,) except xye (M,3) msc (M,2) e5 (M,6)."""
    z = torch.zeros_like(ws)
    raw = torch.stack([ws, sin, cos, z, z, tp, ti, xye[:, 0], xye[:, 1], xye[:, 2], msc[:, 0], msc[:, 1], hs, hc,
                       e5[:, 0], e5[:, 1], e5[:, 2], e5[:, 3], e5[:, 4]], -1)
    x = (raw - m1w.mean) / m1w.scale
    _, mu, _ = m1w.m(x, tid1, (e5[:, 5] / 1.225) ** (1.0 / 3.0), z)
    return mu


def power_loss(qp, bt, f, gs):
    s_ = S[f]; N = s_["_c2"]["N"]; G = bt["n_series"]; B = len(gs); H = PRED_LEN
    q = qp.view(B, G, qp.shape[1], qp.shape[2])[:, :5 * N, :, :H].reshape(B, 5, N, qp.shape[1], H)
    ws_m = q[:, 0, :, I50].clamp(0, 35); ws_s = ((q[:, 0, :, I90] - q[:, 0, :, I10]) / 2.5631).clamp(0.05, 10)
    sn, cs = q[:, 1, :, I50], q[:, 2, :, I50]; nr = torch.sqrt(sn ** 2 + cs ** 2 + 1e-8)
    ti = q[:, 3, :, I50].clamp(0, 1); tp = q[:, 4, :, I50]
    A = FARM_AUX[f]
    gi = np.asarray(gs)[:, None] + np.arange(1, H + 1)[None, :]                          # (B, H)
    cal = torch.tensor(s_["_c2"]["cal"][gi], device=dev)                                   # (B, H, 2)
    e5 = torch.tensor(s_["era5_m1_raw"][np.asarray(gs)], device=dev)                       # (B, 6)
    msc = torch.tensor(A["msc"][np.asarray(gs)], device=dev)                               # (B, 2)
    y = torch.tensor(s_["pv_pow"][gi].transpose(0, 2, 1), device=dev)                      # (B, N, H)
    ex = lambda t: t.reshape(-1)
    bnh = (B, N, H)
    hs = cal[:, None, :, 0].expand(bnh); hc = cal[:, None, :, 1].expand(bnh)
    xye = A["xye"][None, :, None, :].expand(B, N, H, 3).reshape(-1, 3)
    mscb = msc[:, None, None, :].expand(B, N, H, 2).reshape(-1, 2)
    e5b = e5[:, None, None, :].expand(B, N, H, 6).reshape(-1, 6)
    tid = A["tid1"][None, :, None].expand(bnh).reshape(-1)
    put = 0.0
    for zq, wq in zip(GH3_Z, GH3_W):
        put = put + wq * m1_power_grad(M1[f], ex((ws_m + zq * ws_s).clamp(0, 35)), ex(sn / nr), ex(cs / nr), ex(tp), ex(ti),
                                       ex(hs), ex(hc), xye, mscb, tid, e5b)
    yv = ex(y); m = torch.isfinite(yv)
    if m.sum() == 0:
        return torch.zeros((), device=dev)
    return torch.nn.functional.smooth_l1_loss(put[m] / 250.0, yv[m] / 250.0, beta=0.5)


def loss_weights(bt, N):
    """Float mask passed as future_target_mask: Chronos multiplies its quantile loss by it."""
    ft = bt["future_target"]
    w = torch.isfinite(ft).float()
    nt = bt["n_targets"]; G = bt["n_series"]; H = ft.shape[1]
    if a.lossw == "none":
        return None
    per = torch.ones(G)
    if "var" in a.lossw:
        wv = [float(x) for x in a.w_vars.split(",")]
        for v in range(5):
            per[v * N:(v + 1) * N] = wv[v]
    w = w * per.repeat(len(ft) // G)[:, None]
    if "pow" in a.lossw:
        # ws rows: weight by the power-curve slope at the true future wind (where ws errors cost power)
        idx = torch.cat([torch.arange(b * G, b * G + N) for b in range(len(ft) // G)])
        y = torch.nan_to_num(ft[idx], nan=0.0)
        sg = torch.sigmoid((y - 8.5) / 1.8)
        slope = 4 * sg * (1 - sg) * torch.sigmoid((y - 3.0) * 3.0)
        w[idx] = w[idx] * (0.3 + 1.4 * slope)
    if "hor" in a.lossw:
        hw = 1.0 / torch.sqrt(torch.arange(1, H + 1).float()); hw = hw / hw.mean()
        w = w * hw[None, :]
    return w
model.train()
nop = int(math.ceil(PRED_LEN / model.chronos_config.output_patch_size))
if a.L > model.chronos_config.context_length:
    model.chronos_config.context_length = a.L
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, st / a.steps))))


def validate():
    model.eval()
    rows = []
    for f in farms:
        pr = predict_rows(model, S[f], VAL[f], cfg, dev)
        r = score(S[f], VAL[f], pr, M1[f], f); rows.append(r)
    model.train()
    df = pd.concat(rows)
    return df, float(df["Pow_UT"].mean()), float(df["ws_RMSE"].mean())


best = float("inf"); t_start = time.time()
df0, p0, w0 = validate()
print(f"step 0 | val Pow_UT {p0:.1f} ws_RMSE {w0:.3f}", flush=True)
best = p0; model.save_pretrained(os.path.join(out_dir, "best")); df0.to_csv(os.path.join(out_dir, "best_val.csv"), index=False)
with open(log_fp, "a") as fh: fh.write(json.dumps({"step": 0, "val_pow": p0, "val_ws": w0}) + "\n")
run_loss, n_loss = 0.0, 0
rng = np.random.default_rng(a.seed)
for step in range(1, a.steps + 1):
    opt.zero_grad(set_to_none=True)
    for _ in range(a.accum):
        f = farms[rng.integers(len(farms))]                       # 50/50 farm sampling
        gs = rng.choice(POOL[f], size=a.groups, replace=False)
        bt = build_batch(S[f], gs, cfg, with_target=True)
        out = model(context=bt["context"].to(dev), group_ids=bt["group_ids"].to(dev),
                    future_covariates=bt["future_covariates"].to(dev), num_output_patches=nop,
                    future_target=bt["future_target"].to(dev),
                    future_target_mask=(None if (lw := loss_weights(bt, S[f]["_c2"]["N"])) is None else lw.to(dev)))
        loss = out.loss
        if a.pow_w > 0:
            loss = loss + a.pow_w * power_loss(out.quantile_preds, bt, f, gs)
        loss = loss / a.accum
        loss.backward()
        run_loss += float(loss) * a.accum; n_loss += 1
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 50 == 0:
        el = time.time() - t_start
        print(f"step {step} | loss {run_loss/n_loss:.4f} | lr {sched.get_last_lr()[0]:.2e} | {el/60:.1f} min", flush=True)
        run_loss, n_loss = 0.0, 0
    if step % a.eval_every == 0 or step == a.steps or (time.time() - t_start) / 3600 > a.max_hours:
        df, p, w = validate()
        star = ""
        if p < best:
            best = p; star = " *best*"
            model.save_pretrained(os.path.join(out_dir, "best"))
            df.to_csv(os.path.join(out_dir, "best_val.csv"), index=False)
        print(f"step {step} | val Pow_UT {p:.1f} ws_RMSE {w:.3f}{star}", flush=True)
        with open(log_fp, "a") as fh: fh.write(json.dumps({"step": step, "val_pow": p, "val_ws": w, "t_min": (time.time()-t_start)/60}) + "\n")
        if (time.time() - t_start) / 3600 > a.max_hours:
            print("time budget reached"); break
json.dump({"cfg": cfg, "args": vars(a), "best_val_pow": best}, open(os.path.join(out_dir, "meta.json"), "w"))
print("done; best val Pow_UT", best)
