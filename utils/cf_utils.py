# Name: Peter Abdelmasih    Student ID: 223106175
# AIE425 - Assignment 1 (Track C)
# cf_utils.py : user-user similarities, discounting, prediction and metrics.
# Missing ratings are never treated as zeros: every sum below is over co-rated items only.

import numpy as np
import scipy.sparse as sp

MIN_CO = 2   # a neighbour is eligible only if it has at least 2 co-rated items with the target


def build_matrix(df, n_users, n_items):
    """Sparse user x item rating matrix (CSR)."""
    return sp.csr_matrix((df["rating"].values, (df["user_id"].values, df["book_id"].values)),
                         shape=(n_users, n_items))


def user_means(R):
    cnt = np.diff(R.indptr)
    s = np.asarray(R.sum(axis=1)).ravel()
    return np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)


def similarities(R):
    """Returns dict with the co-rating counts and the three similarity matrices
    (raw cosine, mean-centered cosine, Pearson). All of them only use co-rated items.
    Entries that are undefined (too few co-ratings, zero variance) are NaN."""
    R = R.tocsr().astype(float)
    n = R.shape[0]
    B = R.copy()
    B.data[:] = 1.0
    BT = B.T.tocsr()

    co = (B @ BT).toarray()

    # raw cosine: sum r_u r_v / sqrt(sum_common r_u^2 * sum_common r_v^2)
    R2 = R.multiply(R).tocsr()
    P = (R @ R.T).toarray()
    Q = (R2 @ BT).toarray()
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = P / np.sqrt(Q * Q.T)

    # mean centered cosine: same thing but ratings minus the user's overall mean
    mu = user_means(R)
    Rc = R.copy()
    Rc.data = Rc.data - np.repeat(mu, np.diff(R.indptr))
    Rc2 = Rc.multiply(Rc).tocsr()
    Pc = (Rc @ Rc.T).toarray()
    Qc = (Rc2 @ BT).toarray()
    with np.errstate(divide="ignore", invalid="ignore"):
        mcos = Pc / np.sqrt(Qc * Qc.T)
    del Pc, Qc

    # Pearson: means taken over the co-rated items of the pair
    Su = (R @ BT).toarray()
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = P - Su * Su.T / co
        vu = Q - Su * Su / co
        pear = cov / np.sqrt(vu * vu.T)

    out = {"co": co}
    for name, m in [("raw", raw), ("mcos", mcos), ("pearson", pear)]:
        m = np.where(co >= MIN_CO, m, np.nan)
        m[~np.isfinite(m)] = np.nan
        m = np.clip(m, -1, 1)
        np.fill_diagonal(m, np.nan)
        out[name] = m
    return out


def discount(sim, co, beta):
    """Significance weighting: DS = sim * min(co, beta) / beta"""
    if beta is None:
        return sim
    return sim * np.minimum(co, beta) / beta


def top_neighbors(sim_row, k, allowed=None):
    """Indices of the k most similar users with a positive similarity (best first)."""
    s = np.where(np.isnan(sim_row), -np.inf, sim_row)
    if allowed is not None:
        s = np.where(allowed, s, -np.inf)
    cand = np.where(s > 0)[0]
    if len(cand) == 0:
        return cand
    order = cand[np.argsort(-s[cand], kind="stable")]
    return order[:k]


class UserCF:
    """User-based CF predictor.
    For a (user, item) pair we take every user that rated the item and has a positive
    similarity with the target, keep the k most similar ones and average their ratings.
        raw cosine :  r^ = sum(s * r_vi) / sum(s)
        centered   :  r^ = mu_u + sum(s * (r_vi - mu_v)) / sum(|s|)      (mean-centered cos, Pearson)"""

    def __init__(self, R_train, sim, centered):
        self.csc = R_train.tocsc()
        self.mu = user_means(R_train)
        self.sim = sim
        self.centered = centered

    def predict(self, u, items, ks, allowed=None):
        """Predictions for one user and several items, for every k in ks.
        Returns array (len(ks), len(items)) with NaN where no prediction is possible."""
        s = self.sim[u]
        s = np.where(np.isnan(s), 0.0, s)
        if allowed is not None:
            s = np.where(allowed, s, 0.0)
        out = np.full((len(ks), len(items)), np.nan)
        csc = self.csc
        for j, i in enumerate(items):
            a, b = csc.indptr[i], csc.indptr[i + 1]
            rows, vals = csc.indices[a:b], csc.data[a:b]
            sv = s[rows]
            m = sv > 0
            if not m.any():
                continue
            rows, vals, sv = rows[m], vals[m], sv[m]
            order = np.argsort(-sv, kind="stable")
            for t, k in enumerate(ks):
                top = order[:k]
                w = sv[top]
                if self.centered:
                    p = self.mu[u] + (w * (vals[top] - self.mu[rows[top]])).sum() / w.sum()
                else:
                    p = (w * vals[top]).sum() / w.sum()
                out[t, j] = min(5.0, max(1.0, p))
        return out


def evaluate(df, users, predictor, ks, allowed_fn=None):
    """Predict every rating in df (columns user_id, book_id, rating) that belongs to `users`.
    Returns a long DataFrame: user, item, actual and one prediction column per k."""
    import pandas as pd
    users = set(int(u) for u in users)
    d = df[df["user_id"].isin(users)]
    rows = []
    for u, g in d.groupby("user_id"):
        items = g["book_id"].values
        allowed = allowed_fn(u) if allowed_fn else None
        p = predictor.predict(int(u), items, ks, allowed)
        t = pd.DataFrame({"user": int(u), "item": items, "actual": g["rating"].values})
        for a, k in enumerate(ks):
            t[f"pred_k{k}"] = p[a]
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def metrics(res, col):
    """MAE, RMSE (on successful predictions only) and prediction coverage in %."""
    ok = res[col].notna()
    err = res.loc[ok, col] - res.loc[ok, "actual"]
    return {"MAE": float(err.abs().mean()) if ok.any() else np.nan,
            "RMSE": float(np.sqrt((err ** 2).mean())) if ok.any() else np.nan,
            "coverage": 100.0 * ok.sum() / len(res),
            "N": int(ok.sum()), "E": int(len(res))}
