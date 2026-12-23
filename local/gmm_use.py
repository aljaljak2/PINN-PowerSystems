"""
Use a fitted GMM (load from {W}/parquet/train/gmm_models_{farm}.joblib) for:
  * conditional imputation of missing GMM_COLS given observed ones
  * marginal sampling of new synthetic rows
  * evaluation: per-column RMSE / MAE / 90% credible-interval coverage,
                marginal KS vs real, correlation-matrix distance, energy distance
"""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import ks_2samp
from scipy.spatial.distance import cdist


# --------------------------------------------------------------------------- #
#  Covariance handling
# --------------------------------------------------------------------------- #
def _to_full_covs(gmm):
    """Return (K, d, d) covariances regardless of covariance_type."""
    ct, K, d = gmm.covariance_type, gmm.n_components, gmm.means_.shape[1]
    C = gmm.covariances_
    if ct == "full":      return C
    if ct == "diag":      return np.stack([np.diag(c) for c in C])
    if ct == "tied":      return np.broadcast_to(C, (K, d, d)).copy()
    if ct == "spherical": return np.stack([C[k] * np.eye(d) for k in range(K)])
    raise ValueError(ct)


# --------------------------------------------------------------------------- #
#  Core: posterior over components + per-component conditional Gaussian
# --------------------------------------------------------------------------- #
def _cond_params(gmm, z_obs, obs_idx):
    """
    z_obs : (n, n_obs) standardized observed values
    obs_idx : sorted list/array of feature indices that are observed

    Returns
      log_gamma : (n, K)           log posterior mixture weights
      cond_means: (n, K, n_mis)    per-component conditional means
      cond_covs : (K, n_mis, n_mis)
      mis_idx   : (n_mis,)         feature indices that are missing
    """
    covs  = _to_full_covs(gmm)
    w, means = gmm.weights_, gmm.means_
    K, d = gmm.n_components, means.shape[1]
    mis_idx = np.setdiff1d(np.arange(d), obs_idx)
    n, n_mis = z_obs.shape[0], len(mis_idx)

    log_gamma = np.empty((n, K))
    if n_mis == 0:
        for k in range(K):
            S_oo = covs[k][np.ix_(obs_idx, obs_idx)]
            diff = z_obs - means[k, obs_idx]
            sign, ld = np.linalg.slogdet(S_oo)
            if sign <= 0: raise np.linalg.LinAlgError
            sol = np.linalg.solve(S_oo, diff.T)
            log_gamma[:, k] = np.log(w[k]) - 0.5*np.sum(diff.T*sol, axis=0) - 0.5*ld
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        return log_gamma, None, None, mis_idx

    cond_means = np.empty((n, K, n_mis))
    cond_covs  = np.empty((K, n_mis, n_mis))
    for k in range(K):
        S_oo = covs[k][np.ix_(obs_idx, obs_idx)]
        S_mo = covs[k][np.ix_(mis_idx, obs_idx)]
        S_mm = covs[k][np.ix_(mis_idx, mis_idx)]
        diff = z_obs - means[k, obs_idx]
        try:
            sign, ld = np.linalg.slogdet(S_oo)
            if sign <= 0: raise np.linalg.LinAlgError
            sol = np.linalg.solve(S_oo, diff.T)       # S_oo^-1 (z_o - mu_o)
            B   = np.linalg.solve(S_oo, S_mo.T)       # S_oo^-1 S_om
        except np.linalg.LinAlgError:
            S_oo = S_oo + 1e-6*np.eye(S_oo.shape[0])
            sign, ld = np.linalg.slogdet(S_oo)
            sol = np.linalg.solve(S_oo, diff.T)
            B   = np.linalg.solve(S_oo, S_mo.T)
        quad = np.sum(diff.T*sol, axis=0)
        log_gamma[:, k] = np.log(w[k]) - 0.5*quad - 0.5*ld

        # cond mean  = mu_m + S_mo S_oo^-1 (z_o - mu_o)
        cm = means[k, mis_idx][:, None] + S_mo @ sol            # (n_mis, n)
        cond_means[:, k, :] = cm.T
        # cond cov   = S_mm - S_mo S_oo^-1 S_om
        C  = S_mm - S_mo @ B
        C  = 0.5*(C + C.T)
        ev = np.linalg.eigvalsh(C)
        if ev.min() < 1e-8:
            C = C + (1e-8 - ev.min())*np.eye(n_mis)
        cond_covs[k] = C

    log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
    return log_gamma, cond_means, cond_covs, mis_idx


# --------------------------------------------------------------------------- #
#  Public API: impute / sample
# --------------------------------------------------------------------------- #
def impute_posterior_mean(gmm, scaler, df, cols, obs_cols):
    """Return a copy of `df` with all `cols` filled (posterior-mean imputation)."""
    obs_idx = [cols.index(c) for c in obs_cols]
    mis_cols = [c for c in cols if c not in obs_cols]
    mu, sd = scaler.mean_, scaler.scale_
    z_obs = (df[obs_cols].to_numpy(np.float64) - mu[obs_idx]) / sd[obs_idx]
    log_gamma, cm, _, mis_idx = _cond_params(gmm, z_obs, obs_idx)
    gamma = np.exp(log_gamma)
    m = np.einsum("nk,nkm->nm", gamma, cm)                     # (n, n_mis)
    out = df.copy()
    for j, c in enumerate(mis_cols):
        out[c] = m[:, j] * sd[mis_idx[j]] + mu[mis_idx[j]]
    return out


def impute_sample(gmm, scaler, df, cols, obs_cols, n_samples=50,
                  rng=None, chunk=5000):
    """Sample from p(missing | observed). Returns (draws, mis_cols).
    draws has shape (n_rows, n_samples, n_mis) in *original* units."""
    if rng is None: rng = np.random.default_rng()
    obs_idx = [cols.index(c) for c in obs_cols]
    mis_cols = [c for c in cols if c not in obs_cols]
    mu, sd = scaler.mean_, scaler.scale_
    X_obs = df[obs_cols].to_numpy(np.float64)
    n = X_obs.shape[0]
    out = np.empty((n, n_samples, len(mis_cols)))

    for i0 in range(0, n, chunk):
        i1 = min(i0 + chunk, n)
        z_obs = (X_obs[i0:i1] - mu[obs_idx]) / sd[obs_idx]
        log_gamma, cm, cc, mis_idx = _cond_params(gmm, z_obs, obs_idx)
        gamma = np.exp(log_gamma)
        cum = np.cumsum(gamma, axis=1)
        u = rng.random((i1 - i0, n_samples))
        ks = np.clip((u[..., None] > cum[:, None, :]).sum(-1),
                     0, gmm.n_components - 1)                 # (nc, S)
        means_drawn = cm[np.arange(i1 - i0)[:, None], ks]        # (nc, S, m)
        covs_drawn  = cc[ks]                                     # (nc, S, m, m)
        L = np.linalg.cholesky(covs_drawn)
        eps = np.einsum("nsij,nsj->nsi", L, rng.standard_normal((i1-i0, n_samples, len(mis_cols))))
        out[i0:i1] = (means_drawn + eps) * sd[mis_idx] + mu[mis_idx]

    return out, mis_cols


def marginal_sample(gmm, scaler, cols, n, rng=None, bounds=None):
    """New synthetic rows drawn from the marginal GMM."""
    if rng is None: rng = np.random.default_rng()
    gmm.random_state = rng.integers(0, 2**31 - 1)
    Z, _ = gmm.sample(n_samples=n)
    df = pd.DataFrame(scaler.inverse_transform(Z), columns=cols)
    if bounds:
        for c, (lo, hi) in bounds.items():
            if c in df: df[c] = df[c].clip(lo, hi)
    return df


# --------------------------------------------------------------------------- #
#  Evaluation
# --------------------------------------------------------------------------- #
def eval_imputation(gmm, scaler, df_true, cols, obs_cols, n_samples=50, rng=None):
    """RMSE / MAE of posterior-mean imputation, plus 90% credible-interval coverage."""
    if rng is None: rng = np.random.default_rng()
    mis_cols = [c for c in cols if c not in obs_cols]
    truth = df_true[mis_cols].to_numpy()
    pred  = impute_posterior_mean(gmm, scaler, df_true, cols, obs_cols)[mis_cols].to_numpy()
    draws, _ = impute_sample(gmm, scaler, df_true, cols, obs_cols,
                             n_samples=n_samples, rng=rng)
    lo = np.percentile(draws,  5, axis=1)
    hi = np.percentile(draws, 95, axis=1)
    covered = (truth >= lo) & (truth <= hi)
    out = {}
    for j, c in enumerate(mis_cols):
        err = pred[:, j] - truth[:, j]
        out[c] = dict(rmse=float(np.sqrt(np.mean(err**2))),
                      mae =float(np.mean(np.abs(err))),
                      cov90=float(covered[:, j].mean()))
    return out


def eval_distribution(synth_df, real_df, cols, sample_energy=2000, rng=None):
    if rng is None: rng = np.random.default_rng()
    out = {}
    for c in cols:
        out[f"ks_{c}"] = float(ks_2samp(synth_df[c].to_numpy(),
                                        real_df[c].to_numpy()).statistic)
    Sc = synth_df[cols].corr().to_numpy()
    Rc = real_df[cols].corr().to_numpy()
    iu = np.triu_indices(len(cols), k=1)
    out["corr_frobenius"] = float(np.linalg.norm(Sc[iu] - Rc[iu]))
    out["corr_max_abs"]   = float(np.max(np.abs(Sc[iu] - Rc[iu])))
    mu, sd = real_df[cols].mean().to_numpy(), real_df[cols].std().to_numpy()
    Zs = (synth_df[cols].to_numpy() - mu) / sd
    Zr = (real_df[cols].to_numpy() - mu) / sd
    S = Zs[rng.choice(len(Zs), size=min(sample_energy, len(Zs)), replace=False)]
    R = Zr[rng.choice(len(Zr), size=min(sample_energy, len(Zr)), replace=False)]
    out["energy_distance"] = float(2*cdist(S, R).mean()
                                   - cdist(S, S).mean() - cdist(R, R).mean())
    return out