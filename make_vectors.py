"""make_vectors.py: build stocks.csv and managers.csv for HW4.

Run offline from the folder that holds data/ and external.parquet:
    python make_vectors.py            # writes stocks.csv and managers.csv
Needs numpy, pandas, scipy, scikit-learn and pyarrow. Deterministic: fixed seed, full-batch
L-BFGS, no threading-dependent randomness.

Model, fitted on 13F holdings public by 2026-03-02 (logit space):
    logit P(investor i reports stock s at a quarter-end)
        = b_i (1 - new_s) + c_s + a_i new_s + U_i . V_s
b_i activity in established stocks, c_s popularity, a_i appetite for new
listings (new_s = 1 for a 2025 or 2026 listing; prior from holdings-only
investor traits), U_i . V_s an 11-dim taste interaction.
Stage 1 fits all of these from holdings alone (weighted logistic loss, L2).
Stage 2 maps content x_s (SIC groups + 4 PCs of the bge-base embedding and 16
TF-IDF/SVD components of the company's business description, all from
external.parquet) to V_s by ridge
regression on stocks with holdings; a 2026 listing gets V_s = x_s W.
All content transformations are fitted on companies eligible at the cutoff and
applied, frozen, to each 2026 listing's own pre-IPO prospectus.

The score is written exactly as a cosine: two padding dimensions give every
investor vector the same norm and every stock vector the same norm, so
cos(u_i, v_s) = logit(i, s) / (R_u R_v), strictly increasing in the logit.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = "2026-03-02"          # holdings must be public by this date
DIM = 16
SEED = 20260302

# Hyper-parameters chosen on the 2025 backtests (see design.md).
PARAMS = dict(
    K=11,                # latent taste dimensions (16 = 3 bias dims + K + 2 padding)
    q_weights={0: 1.0, 1: 0.8, 2: 0.7, 3: 0.6},   # weight by quarters before the latest
    lam_u=1.0, lam_e=10.0, lam_w=3.0, lam_b=1.0, lam_a=0.3,
    two_stage=True,      # holdings-only fit, then content -> taste ridge map
    ridge=300.0,         # ridge penalty of that map
    n_text_pcs=4,        # PCA components of the bge-base text embedding
    tfidf_k=16,          # SVD components of word TF-IDF of the same text
    min_sic_count=3,     # SIC 2-digit groups with fewer stocks are pooled
    cold_scale=1.0,
    maxiter=8000,
)


# ----------------------------------------------------------------------------- data
def load(data_dir):
    rd = lambda f: pd.read_csv(os.path.join(data_dir, f), dtype=str)
    h = rd("holdings.csv")
    f = rd("filings.csv")
    c = rd("companies.csv")
    m = rd("manager_info.csv")
    h["value_usd"] = h["value_usd"].astype(float)
    return h, f, c, m


def build_obs(h, f, comp, managers, cutoff, q_weights, hide_stocks=(), pos_value=0.0):
    """Aggregated observations as two dense investor x stock matrices.

    For every quarter-end whose report is public by `cutoff`, each investor
    that filed for it is paired with each stock listed on or before it
    (weight w_q); Ysum adds w_q where the investor held the stock.  Pairs
    never observed have weight 0 (no information, not "not held")."""
    mid = {m: k for k, m in enumerate(managers)}
    sid = {s: k for k, s in enumerate(comp["stock_id"])}
    f = f[f["filing_date"] <= cutoff]
    h = h[h["filing_date"] <= cutoff]
    quarters = sorted(f["quarter_end"].unique(), reverse=True)
    listed = comp["listing_date"].fillna("").to_numpy()
    hide = comp["stock_id"].isin(set(hide_stocks)).to_numpy()
    n_i, n_s = len(managers), len(comp)
    Wsum, Ysum = np.zeros((n_i, n_s)), np.zeros((n_i, n_s))
    for lag, q in enumerate(quarters):
        w = q_weights.get(lag, 0.0)
        if w <= 0:
            continue
        rows = np.zeros(n_i, bool)
        rows[[mid[x] for x in f.loc[f["quarter_end"] == q, "manager_id"]]] = True
        cols = ((listed == "") | (listed <= q)) & ~hide
        Wsum += w * np.outer(rows, cols)
        hq = h[h["quarter_end"] == q]
        Yq = np.zeros((n_i, n_s))
        Yq[hq["manager_id"].map(mid).to_numpy(), hq["stock_id"].map(sid).to_numpy()] = 1.0
        mask = np.outer(rows, cols)
        if pos_value:
            # larger positions (percentile within the investor's report) count as stronger positives
            pct = hq.groupby("manager_id")["value_usd"].rank(pct=True).to_numpy()
            extra = np.zeros((n_i, n_s))
            extra[hq["manager_id"].map(mid).to_numpy(), hq["stock_id"].map(sid).to_numpy()] = pos_value * pct
            Wsum += w * extra * mask
            Yq = Yq + extra
        Ysum += w * Yq * mask
    return Wsum, Ysum


def content_features(comp, ext, p, decision_date):
    """x_s, built so that nothing published after a company's own date shapes it.

    Every transformation (embedding PCA, TF-IDF vocabulary and idf, its SVD, SIC
    groups, centring and scaling) is fitted only on companies eligible at
    `decision_date`: established stocks and earlier listings whose source filing
    predates it.  The fitted transforms are then frozen and applied to each later
    listing on its own, using only its pre-listing prospectus.  Text that is not
    usable at the decision date (e.g. a 10-K filed later) is treated as missing.
    SIC codes are treated as static industry labels."""
    if ext is None:
        return None
    ext = ext.set_index("stock_id").reindex(comp["stock_id"])
    new = (comp["status"] != "established").to_numpy()
    lst = comp["listing_date"].fillna("").to_numpy()
    fdate = ext["filing_date"].fillna("").astype(str).to_numpy() if "filing_date" in ext else np.full(len(comp), "")
    has_text = (ext["n_chars"].fillna(0).to_numpy() > 0) if "n_chars" in ext else np.ones(len(comp), bool)
    known = ~new | (lst < decision_date)                    # trading at the decision date
    fit_rows = known & has_text & (fdate != "") & (fdate < decision_date)
    cold = new & (lst >= decision_date)                      # later listings: own pre-IPO text only
    usable = fit_rows | (cold & has_text & (fdate != "") & (fdate < lst))

    def project(M, k):
        """PCA fitted on fit_rows, applied to usable rows; others missing (NaN)."""
        mu = M[fit_rows].mean(axis=0)
        _, _, Vt = np.linalg.svd(M[fit_rows] - mu, full_matrices=False)
        k = min(k, max(1, fit_rows.sum() - 1))
        Vt = Vt[:k] * np.sign(Vt[np.arange(k), np.abs(Vt[:k]).argmax(axis=1)])[:, None]
        out = np.full((len(M), k), np.nan)
        out[usable] = (M[usable] - mu) @ Vt.T
        return out

    parts = []
    emb_cols = [c for c in ext.columns if c.startswith("emb_")]
    if emb_cols and p["n_text_pcs"] > 0:
        E = ext[emb_cols].to_numpy(dtype=float)
        E = np.where(np.isfinite(E), E, 0.0)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
        parts.append(project(E, p["n_text_pcs"]))
    if p.get("tfidf_k", 0) and "text" in ext.columns:
        from sklearn.feature_extraction.text import TfidfVectorizer
        txt = ext["text"].fillna("").str.replace(r"[^A-Za-z ]+", " ", regex=True).to_numpy()
        vec = TfidfVectorizer(min_df=3, max_df=0.5, stop_words="english", sublinear_tf=True,
                              token_pattern=r"(?u)\b[a-zA-Z]{3,}\b").fit(txt[fit_rows])
        T = np.zeros((len(txt), len(vec.vocabulary_)))
        T[usable] = vec.transform(txt[usable]).toarray()        # each document on its own
        parts.append(project(T, p["tfidf_k"]))
    if "sic" in ext.columns and p.get("use_sic", True):
        sic = pd.to_numeric(ext["sic"], errors="coerce").fillna(0).astype(int).to_numpy()
        edges = [1000, 1500, 1800, 4000, 5000, 5200, 6000, 6800, 9000]
        div = np.searchsorted(edges, sic, side="right")
        g2 = sic // 100
        vals, counts = np.unique(g2[known], return_counts=True)
        keep = vals[(counts >= p["min_sic_count"]) & (vals > 0)]
        D = [(div == d).astype(float) for d in range(len(edges) + 1)]
        D += [(g2 == g).astype(float) for g in keep]
        parts.append(np.column_stack(D))
    X = np.hstack(parts)
    # Centre within established stocks and within new listings separately (means from
    # eligible rows only), so content carries industry, not "is a prospectus".
    ref = known & np.isfinite(X).all(axis=1)
    for g in (new, ~new):
        base = ref & g if (ref & g).sum() >= 5 else ref
        X[g] = X[g] - np.nanmean(X[base], axis=0)
    X = np.where(np.isfinite(X), X, 0.0)                      # missing text -> group mean
    sd = X[known].std(axis=0)
    return X[:, sd > 0] / sd[sd > 0]


def investor_features(h, f, comp, managers, cutoff):
    """Holdings-only investor traits that may predict appetite for new listings:
    quarter-on-quarter turnover in established stocks and number of
    established positions (log), standardised."""
    est = set(comp.loc[comp["status"] == "established", "stock_id"])
    h = h[(h["filing_date"] <= cutoff) & h["stock_id"].isin(est)]
    f = f[f["filing_date"] <= cutoff]
    qs = sorted(f["quarter_end"].unique())
    sets = {(m, q): set() for m, q in zip(f["manager_id"], f["quarter_end"])}
    for m, q, s in zip(h["manager_id"], h["quarter_end"], h["stock_id"]):
        sets[(m, q)].add(s)
    turn, npos = [], []
    for m in managers:
        t = [len(sets[(m, a)] ^ sets[(m, b)]) / max(1, len(sets[(m, a)] | sets[(m, b)]))
             for a, b in zip(qs, qs[1:]) if (m, a) in sets and (m, b) in sets]
        turn.append(np.mean(t) if t else np.nan)
        last = [q for q in qs if (m, q) in sets]
        npos.append(np.log1p(len(sets[(m, last[-1])])) if last else np.nan)
    Z = np.column_stack([turn, npos])
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z, axis=0))
    sd = Z.std(axis=0)
    return (Z - Z.mean(axis=0)) / np.where(sd > 0, sd, 1)


# ----------------------------------------------------------------------------- model
def fit(obs, n_i, n_s, is_new, X, p, seed=SEED, Zi=None):
    Wsum, Ysum = obs
    Zi = np.zeros((n_i, 0)) if Zi is None else Zi
    K = p["K"]
    P = 0 if X is None else X.shape[1]
    rng = np.random.default_rng(seed)
    seen = Wsum.sum(0) > 0
    shapes = [("mu", (1,)), ("a0", (1,)), ("b", (n_i,)), ("c", (n_s,)), ("a", (n_i,)), ("g", (Zi.shape[1],)),
              ("U", (n_i, K)), ("E", (n_s, K)), ("W", (P, K))]
    sizes = [int(np.prod(s)) for _, s in shapes]
    x0 = np.concatenate([
        [-1.0], [-2.0], np.zeros(n_i), np.zeros(n_s), np.zeros(n_i), np.zeros(Zi.shape[1]),
        0.1 * rng.standard_normal(n_i * K), (0.1 * rng.standard_normal((n_s, K)) * seen[:, None]).ravel(),
        0.01 * rng.standard_normal(P * K)])
    newf = is_new.astype(float)
    lam_e = p["lam_e"]
    mask_e = seen[:, None].astype(float)                 # unseen stocks: E_s fixed at 0
    Xm = X if P else np.zeros((n_s, 0))

    def unpack(x):
        out, o = {}, 0
        for (n, sh), sz in zip(shapes, sizes):
            out[n] = x[o:o + sz].reshape(sh); o += sz
        return out

    def f(x):
        q = unpack(x)
        V = q["E"] + Xm @ q["W"]
        A = q["a0"][0] + Zi @ q["g"] + q["a"]
        Z = q["mu"][0] + np.outer(q["b"], 1 - newf) + q["c"][None, :] + np.outer(A, newf) + q["U"] @ V.T
        loss = np.sum(Wsum * np.logaddexp(0, Z) - Ysum * Z)
        R = Wsum / (1 + np.exp(-Z)) - Ysum
        lb = p["lam_b"]
        g = {"mu": np.array([R.sum()]), "a0": np.array([(R @ newf).sum()])}
        g["b"] = R @ (1 - newf) + 2 * lb * q["b"]
        g["g"] = Zi.T @ (R @ newf) + 2 * q["g"]
        g["c"] = R.sum(0) + 2 * lb * q["c"]
        g["a"] = R @ newf + 2 * p["lam_a"] * q["a"]
        g["U"] = R @ V + 2 * p["lam_u"] * q["U"]
        gV = R.T @ q["U"]
        g["E"] = (gV + 2 * lam_e * q["E"]) * mask_e
        g["W"] = Xm.T @ gV + 2 * p["lam_w"] * q["W"]
        loss += (q["g"] @ q["g"] + lb * (q["b"] @ q["b"] + q["c"] @ q["c"]) + p["lam_a"] * q["a"] @ q["a"]
                 + p["lam_u"] * np.sum(q["U"] ** 2) + np.sum(lam_e * q["E"] ** 2)
                 + p["lam_w"] * np.sum(q["W"] ** 2))
        return loss, np.concatenate([np.ravel(g[n]) for n, _ in shapes])

    res = minimize(f, x0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=p["maxiter"], maxcor=30, gtol=1e-7, ftol=0.0))
    for _ in range(3):   # restarts polish the optimum so reruns agree to ~1e-8
        res = minimize(f, res.x, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=p["maxiter"], maxcor=30, gtol=1e-7, ftol=0.0))
    q = unpack(res.x)
    q["E"][~seen] = 0.0                                  # cold-start stocks: content only
    q["V"] = q["E"] + Xm @ q["W"]
    # Shrink the content-only vectors of cold-start stocks: ranking investors for
    # one listing then leans more on appetite a_i; comparisons between listings
    # (Test 2) are unchanged by a common scale.
    q["V"][~seen] *= p.get("cold_scale", 1.0)
    # Fold the global intercepts into the per-investor terms.
    q["c"] = np.where(seen, q["c"], 0.0) + q["mu"][0]
    q["a"] = q["a"] + q["a0"][0] + Zi @ q["g"]
    # Canonical form: the fit only identifies the product U V^T, so rotate the
    # factors to its SVD (U = P S^1/2, V = Q S^1/2, fixed signs). This leaves every
    # score unchanged and makes the printed numbers reproducible across machines.
    P_, s_, Qt = np.linalg.svd(q["U"] @ q["V"].T, full_matrices=False)
    P_, s_, Q_ = P_[:, :K], s_[:K], Qt[:K].T
    sign = np.sign(Q_[np.abs(Q_).argmax(axis=0), range(K)])
    q["U"] = P_ * np.sqrt(s_) * sign
    q["V"] = Q_ * np.sqrt(s_) * sign
    q["fit"] = res
    return q


def fit_two_stage(obs, n_i, n_s, is_new, X, p, Zi):
    """Stage 1: holdings-only fit. Stage 2: ridge map from content x_s to the fitted
    taste vectors V_s of stocks with holdings; a stock without holdings gets
    V_s = cold_scale * x_s W."""
    q = fit(obs, n_i, n_s, is_new, None, p, Zi=Zi)
    seen = obs[0].sum(0) > 0
    if X is None:
        return q
    train = seen & (is_new if p.get("ridge_on") == "new" else np.ones(n_s, bool))
    Xt, Vt = X[train], q["V"][train]
    W = np.linalg.solve(Xt.T @ Xt + p["ridge"] * np.eye(X.shape[1]), Xt.T @ Vt)
    cold = X[~seen] @ W
    if p.get("knn", 0):
        # nearest seen stocks by content (cosine on x), similarity-weighted mean of their V
        Xs = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        S = Xs[~seen] @ Xs[train].T
        k = p["knn"]
        idx = np.argsort(-S, axis=1)[:, :k]
        w = np.take_along_axis(S, idx, axis=1).clip(min=0) + 1e-9
        knn = (w[:, :, None] * Vt[idx]).sum(1) / w.sum(1, keepdims=True)
        cold = (1 - p.get("knn_mix", 1.0)) * cold + p.get("knn_mix", 1.0) * knn
    if p.get("new_mean", 0):
        # average taste of the 2025 listings that already have holders
        ref = seen & is_new
        if ref.any():
            cold = cold + p["new_mean"] * q["V"][ref].mean(axis=0)
    q["V"][~seen] = p.get("cold_scale", 1.0) * cold
    q["W"] = W
    return q


def score(q, is_new):
    n = is_new.astype(float)
    return np.outer(q["b"], 1 - n) + q["c"][None, :] + np.outer(q["a"], n) + q["U"] @ q["V"].T


def to_vectors(q, is_new):
    """Exact cosine embedding of the fitted logit: 3 bias dims + K + 2 padding."""
    n_i, n_s, K = len(q["b"]), len(q["c"]), q["U"].shape[1]
    cu = np.column_stack([q["b"], np.ones(n_i), q["a"], q["U"]])
    cv = np.column_stack([1.0 - is_new, q["c"], is_new.astype(float), q["V"]])
    Ru = np.sqrt((cu ** 2).sum(1).max()) * 1.01
    Rv = np.sqrt((cv ** 2).sum(1).max()) * 1.01
    pu = np.sqrt(Ru ** 2 - (cu ** 2).sum(1))
    pv = np.sqrt(Rv ** 2 - (cv ** 2).sum(1))
    u = np.column_stack([cu, pu, np.zeros(n_i)])
    v = np.column_stack([cv, np.zeros(n_s), pv])
    pad = DIM - u.shape[1]
    if pad > 0:
        u = np.column_stack([u, np.zeros((n_i, pad))])
        v = np.column_stack([v, np.zeros((n_s, pad))])
    return u / Ru, v / Rv


# ----------------------------------------------------------------------------- main
def build(data_dir, ext_path, cutoff=CUTOFF, p=PARAMS, hide_stocks=()):
    h, f, c, m = load(data_dir)
    managers = m["manager_id"].tolist()
    ext = pd.read_parquet(ext_path) if ext_path and os.path.exists(ext_path) else None
    X = content_features(c, ext, p, cutoff)
    is_new = (c["status"] != "established").to_numpy()
    obs = build_obs(h, f, c, managers, cutoff, p["q_weights"], hide_stocks, p.get("pos_value", 0.0))
    Zi = investor_features(h, f, c, managers, cutoff) if p.get("inv_feats", True) else None
    q = fit_two_stage(obs, len(managers), len(c), is_new, X, p, Zi) if p.get("two_stage") else \
        fit(obs, len(managers), len(c), is_new, X, p, Zi=Zi)
    return q, is_new, c, m


def main():
    ext_path = os.path.join(HERE, "external.parquet")
    q, is_new, c, m = build(os.path.join(HERE, "data"), ext_path)
    u, v = to_vectors(q, is_new)
    cols = [f"d{j}" for j in range(1, DIM + 1)]
    st = pd.DataFrame(v, columns=cols); st.insert(0, "stock_id", c["stock_id"].values)
    mg = pd.DataFrame(u, columns=cols); mg.insert(0, "manager_id", m["manager_id"].values)
    st.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10f")
    mg.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.10f")
    print("wrote stocks.csv", st.shape, "and managers.csv", mg.shape,
          "| content features:", "none" if not os.path.exists(ext_path) else "external.parquet")


if __name__ == "__main__":
    main()
