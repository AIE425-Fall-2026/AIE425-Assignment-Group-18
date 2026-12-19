"""
AIE425 Intelligent Recommender Systems - Assignment 1
Track D: Section 2 Part 2 - Item-Based CF: Reliability and Prediction Stability

Consistent with Track C (utils/cf_utils.py):
  - MIN_CO = 2 co-ratings required for a similarity to be defined
  - discount: DS = sim * min(co, beta) / beta   (beta=None -> no discount)
  - only positive similarities are used as neighbours
  - user means computed on training data only
  - predictions clipped to [1, 5]

Item-based method:
  - Adjusted cosine similarity on user-mean-centered ratings:
        sim_adj(i,j) = sum_u (r_ui - mu_u)(r_uj - mu_u)
                       / sqrt( sum_u (r_ui - mu_u)^2 * sum_u (r_uj - mu_u)^2 )
    summed over common raters u of items i and j.
  - Item-pair significance weighting uses the number of common raters co(i,j).
  - Prediction for user u, target item i:
        r_hat = mu_u + sum_{j in N_k(i;u)} s_ij * (r_uj - mu_u) / sum_{j in N_k(i;u)} s_ij
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_root():
    p = Path(__file__).resolve().parent
    for cand in [p, *p.parents]:
        if (cand / "utils" / "cf_utils.py").exists() or \
           (cand / "results" / "data" / "train_full.csv").exists():
            return cand
    raise RuntimeError("Could not locate repo root (utils/cf_utils.py not found).")


ROOT = find_root()
sys.path.insert(0, str(ROOT / "utils"))

from data_prep import load, SEED                             # noqa: E402
from cf_utils import (build_matrix, similarities, discount,  # noqa: E402
                      UserCF, evaluate, metrics, user_means)

OUT = ROOT / "results" / "section2_item_based"
OUT.mkdir(parents=True, exist_ok=True)

MIN_CO = 2
BETAS = [None, 5, 10, 20, 40]
KS = [5, 10, 20, 40]
K_MAIN = 10

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)


def title(t):
    print("\n" + "=" * 95 + "\n" + t + "\n" + "=" * 95)


def _fancy_vals(mat, rows, cols):
    """Return mat[rows[i], cols[i]] as a flat float64 array."""
    res = mat[rows, cols]
    if hasattr(res, "toarray"):
        return np.asarray(res.toarray(), dtype=np.float64).ravel()
    return np.asarray(res, dtype=np.float64).ravel()


def item_similarities(R, min_co=MIN_CO):
    """
    Item-item adjusted cosine on user-mean-centered ratings.
    Returns (sim_csr, co_csr, mu) with identical sparsity patterns.
    """
    R = R.tocsr().astype(np.float64)
    n_users, n_items = R.shape
    mu = user_means(R)

    B = R.copy()
    B.data[:] = 1.0

    Rc = R.copy()
    Rc.data -= np.repeat(mu, np.diff(R.indptr))
    Rc2 = Rc.multiply(Rc).tocsr()

    for m in (B, Rc, Rc2):
        m.sum_duplicates()
        m.sort_indices()

    t0 = time.time()
    co_items = (B.T @ B).tocsr()
    P = (Rc.T @ Rc).tocsr()
    Q = (Rc2.T @ B).tocsr()
    for m in (co_items, P, Q):
        m.sum_duplicates()
        m.sort_indices()
    QT = Q.T.tocsr()
    QT.sum_duplicates()
    QT.sort_indices()
    print(f"   sparse products built in {time.time() - t0:.1f}s: "
          f"nnz(co)={co_items.nnz:,}, nnz(P)={P.nnz:,}, nnz(Q)={Q.nnz:,}")

    co_coo = co_items.tocoo()
    keep = (co_coo.data >= min_co) & (co_coo.row < co_coo.col)  # upper triangle only
    rows = co_coo.row[keep].astype(np.int32)
    cols = co_coo.col[keep].astype(np.int32)
    co_vals = co_coo.data[keep].astype(np.int32)

    print(f"   pairs with co >= {min_co} (upper triangle): {len(rows):,}")

    if len(rows) == 0:
        empty_f = sp.csr_matrix((n_items, n_items), dtype=np.float32)
        empty_i = sp.csr_matrix((n_items, n_items), dtype=np.int32)
        return empty_f, empty_i, mu

    P_vals = _fancy_vals(P, rows, cols)
    Q_ij = _fancy_vals(Q, rows, cols)
    Q_ji = _fancy_vals(QT, rows, cols)

    denom = np.sqrt(np.maximum(Q_ij * Q_ji, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(denom > 0, P_vals / denom, np.nan)
    sim = np.clip(sim, -1.0, 1.0)
    keep2 = np.isfinite(sim) & (sim != 0) & (denom > 0)

    print(f"   after finite/non-zero filter: {int(keep2.sum()):,} pairs kept")

    r_f = rows[keep2]
    c_f = cols[keep2]
    s_f = sim[keep2].astype(np.float32)
    co_f = co_vals[keep2]

    all_rows = np.concatenate([r_f, c_f])
    all_cols = np.concatenate([c_f, r_f])
    all_sim = np.concatenate([s_f, s_f])
    all_co = np.concatenate([co_f, co_f])

    sim_csr = sp.csr_matrix((all_sim, (all_rows, all_cols)),
                            shape=(n_items, n_items), dtype=np.float32)
    co_csr = sp.csr_matrix((all_co, (all_rows, all_cols)),
                           shape=(n_items, n_items), dtype=np.int32)
    print(f"   sim matrix nnz: {sim_csr.nnz:,}")
    return sim_csr, co_csr, mu


def item_cf_eval(df, users, R_train, sim_csr, co_csr, mu_train,
                 betas=BETAS, ks=KS, n_items=None, store_pairs=False):
    if n_items is None:
        n_items = R_train.shape[1]

    users_set = set(int(u) for u in users)
    d = df[df["user_id"].isin(users_set)]
    E_total = len(d)

    R = R_train.tocsr()
    indptr_R, indices_R, data_R = R.indptr, R.indices, R.data
    sp_sim, sp_co = sim_csr, co_csr

    if store_pairs:
        out_rows = []
    else:
        acc = {(b, k): [0.0, 0.0, 0] for b in betas for k in ks}

    pred_cols = [(0 if b is None else b, k) for b in betas for k in ks]

    for u, g in d.groupby("user_id"):
        u = int(u)
        aR, bR = indptr_R[u], indptr_R[u + 1]
        train_items = indices_R[aR:bR]
        train_ratings = data_R[aR:bR]
        mu_u = mu_train[u] if len(train_items) > 0 else np.nan

        if len(train_items) == 0:
            if store_pairs:
                for _, row in g.iterrows():
                    rec = {"user": u, "item": int(row["book_id"]),
                           "actual": float(row["rating"])}
                    for bc, k in pred_cols:
                        rec[f"pred_b{bc}_k{k}"] = np.nan
                    out_rows.append(rec)
            continue

        centered = train_ratings - mu_u
        mask = np.zeros(n_items, dtype=bool)
        mask[train_items] = True
        pos_arr = np.full(n_items, -1, dtype=np.int32)
        pos_arr[train_items] = np.arange(len(train_items), dtype=np.int32)

        items = g["book_id"].values.astype(int)
        actuals = g["rating"].values.astype(float)

        for item, actual in zip(items, actuals):
            preds = {(b, k): np.nan for b in betas for k in ks}
            a, b = sp_sim.indptr[item], sp_sim.indptr[item + 1]
            if b > a:
                cols = sp_sim.indices[a:b]
                vals = sp_sim.data[a:b]
                co_vals = sp_co.data[a:b]

                m = mask[cols]
                if m.any():
                    sel_cols = cols[m]
                    s0 = vals[m].astype(np.float64)
                    c0 = co_vals[m].astype(np.float64)
                    pm = s0 > 0
                    if pm.any():
                        s0 = s0[pm]
                        c0 = c0[pm]
                        cu = centered[pos_arr[sel_cols[pm]]]
                        for bta in betas:
                            sb = s0 if bta is None else s0 * np.minimum(c0, bta) / float(bta)
                            order = np.argsort(-sb)
                            for k in ks:
                                top = order[:k]
                                w = sb[top]
                                den = w.sum()
                                if den > 0:
                                    p = mu_u + np.dot(w, cu[top]) / den
                                    p = min(5.0, max(1.0, float(p)))
                                    preds[(bta, k)] = p

            if store_pairs:
                rec = {"user": u, "item": int(item), "actual": float(actual)}
                for bc, k in pred_cols:
                    bta = None if bc == 0 else bc
                    rec[f"pred_b{bc}_k{k}"] = preds[(bta, k)]
                out_rows.append(rec)
            else:
                for bta in betas:
                    for k in ks:
                        p = preds[(bta, k)]
                        if not np.isnan(p):
                            err = p - actual
                            acc[(bta, k)][0] += abs(err)
                            acc[(bta, k)][1] += err * err
                            acc[(bta, k)][2] += 1

    if store_pairs:
        return pd.DataFrame(out_rows), None

    rows_out = []
    for bta in betas:
        bc = 0 if bta is None else bta
        for k in ks:
            abs_s, sq_s, n = acc[(bta, k)]
            rows_out.append({
                "beta": bc, "k": k,
                "MAE": (abs_s / n) if n > 0 else np.nan,
                "RMSE": np.sqrt(sq_s / n) if n > 0 else np.nan,
                "coverage": 100.0 * n / E_total if E_total > 0 else np.nan,
                "N": n, "E": E_total,
            })
    return None, pd.DataFrame(rows_out)


def best_by_validation(table):
    ok = table[table["coverage"] >= table["coverage"].max() - 2.0]
    return ok.sort_values("MAE").iloc[0]


def main():
    t_global = time.time()
    data, n_users, n_items = load()
    targets = data["targets"]
    tu = targets["user"].astype(int).tolist()

    test_target = data["test"][data["test"]["user_id"].isin(tu)].copy()
    print(f"Loaded: n_users={n_users}, n_items={n_items}")
    print(f"Target users: {len(tu)} | eligible test pairs E: {len(test_target)} (expected 689)")

    R_sub = build_matrix(data["train_sub"], n_users, n_items)
    R_full = build_matrix(data["train_full"], n_users, n_items)

    title("Building item-item adjusted cosine similarity")
    t0 = time.time()
    sim_sub, co_sub, mu_sub = item_similarities(R_sub)
    t_item_sub = time.time() - t0
    print(f"train_sub item similarities: {sim_sub.nnz:,} nonzeros, {t_item_sub:.1f}s")

    t0 = time.time()
    sim_full, co_full, mu_full = item_similarities(R_full)
    t_item_full = time.time() - t0
    print(f"train_full item similarities: {sim_full.nnz:,} nonzeros, {t_item_full:.1f}s")

    # popularity
    B_full = R_full.copy()
    B_full.data[:] = 1.0
    item_train_count = np.asarray(B_full.sum(axis=0)).ravel().astype(int)
    item_rating_sum = np.asarray(R_full.sum(axis=0)).ravel().astype(float)
    item_mean = np.divide(item_rating_sum, item_train_count,
                          out=np.full(n_items, np.nan), where=item_train_count > 0)

    title("Selecting 20 target items (10 popular + 10 infrequent)")
    order_pop = np.lexsort((np.arange(n_items), -item_train_count))
    popular_items = order_pop[:10].tolist()

    # infrequent: bottom quartile of items with count >= 5 (so they have a chance of co-raters)
    eligible_infreq = np.where(item_train_count >= 5)[0]
    if len(eligible_infreq) == 0:
        eligible_infreq = np.where(item_train_count >= MIN_CO)[0]
    cutoff = np.percentile(item_train_count[eligible_infreq], 25)
    infreq_pool = eligible_infreq[item_train_count[eligible_infreq] <= cutoff]
    if len(infreq_pool) < 10:
        infreq_pool = eligible_infreq
    order_inf = np.lexsort((infreq_pool, item_train_count[infreq_pool]))
    infrequent_items = infreq_pool[order_inf][:10].tolist()

    target_items = popular_items + infrequent_items
    ti_df = pd.DataFrame({
        "book_id": target_items,
        "category": ["popular"] * 10 + ["infrequent"] * 10,
        "train_count": [int(item_train_count[i]) for i in target_items],
        "train_mean_rating": [float(item_mean[i]) for i in target_items],
    })
    ti_df.to_csv(OUT / "case1_target_items_selected.csv", index=False)
    print(ti_df.to_string(index=False))

    title("Case study 1: top-10 similar items per target item (adjusted cosine, no discount)")
    top_rows = []
    for i in target_items:
        a, b = sim_full.indptr[i], sim_full.indptr[i + 1]
        cols = sim_full.indices[a:b]
        vals = sim_full.data[a:b]
        co_vals = co_full.data[a:b]
        if len(cols) == 0:
            continue
        order = np.argsort(-vals)
        for rank, pos in enumerate(order[:10], start=1):
            j = int(cols[pos])
            top_rows.append({
                "target_item": i,
                "target_category": ti_df.set_index("book_id").loc[i, "category"],
                "rank": rank, "neighbor_item": j,
                "sim_adj": float(vals[pos]),
                "co_raters": int(co_vals[pos]),
                "target_train_count": int(item_train_count[i]),
                "neighbor_train_count": int(item_train_count[j]),
                "target_mean_rating": float(item_mean[i]),
                "neighbor_mean_rating": float(item_mean[j]),
            })
    top_df = pd.DataFrame(top_rows)
    top_df.to_csv(OUT / "case1_target_items_top10_similar.csv", index=False)
    print(f"total top-10 rows: {len(top_df)}")
    if len(top_df):
        print(top_df.head(20).to_string(index=False))

    title("Case study 2: validation selection for adjusted cosine (all users, train_sub)")
    all_users = range(n_users)
    t0 = time.time()
    _, val_tab = item_cf_eval(data["val"], all_users, R_sub, sim_sub, co_sub, mu_sub,
                              betas=BETAS, ks=KS, n_items=n_items, store_pairs=False)
    t_val = time.time() - t0
    val_tab["method"] = "Adjusted cosine"
    val_tab.to_csv(OUT / "item_validation_all_configs.csv", index=False)
    print(f"validation prediction scan took {t_val:.1f}s")
    print(val_tab.round(4).to_string(index=False))

    win_item = best_by_validation(val_tab)
    best_beta = int(win_item["beta"])
    best_k = int(win_item["k"])
    print(f"\nItem-based best on validation: beta={best_beta}, k={best_k}, "
          f"val MAE={win_item['MAE']:.4f}, coverage={win_item['coverage']:.2f}%")

    title("Item-based predictions on 30 target users (E = 689 pairs, train_full)")
    t0 = time.time()
    test_pairs_df, _ = item_cf_eval(test_target, tu, R_full, sim_full, co_full, mu_full,
                                    betas=BETAS, ks=KS, n_items=n_items, store_pairs=True)
    t_item_pred = time.time() - t0
    print(f"item-based prediction on E took {t_item_pred:.2f}s")
    test_pairs_df.to_csv(OUT / "item_test_all_predictions.csv", index=False)

    test_metric_rows = []
    for bta in BETAS:
        bc = 0 if bta is None else bta
        for k in KS:
            col = f"pred_b{bc}_k{k}"
            ok = test_pairs_df[col].notna()
            err = test_pairs_df.loc[ok, col] - test_pairs_df.loc[ok, "actual"]
            test_metric_rows.append({
                "method": "Adjusted cosine", "beta": bc, "k": k,
                "MAE": float(err.abs().mean()) if ok.any() else np.nan,
                "RMSE": float(np.sqrt((err ** 2).mean())) if ok.any() else np.nan,
                "coverage": 100.0 * ok.sum() / len(test_pairs_df),
                "N": int(ok.sum()), "E": len(test_pairs_df),
            })
    test_tab = pd.DataFrame(test_metric_rows)
    test_tab.to_csv(OUT / "item_test_all_configs.csv", index=False)
    print("\nItem-based test metrics on E:")
    print(test_tab.round(4).to_string(index=False))

    title("Track C best user-based config on the same E: mcos, beta=20, k=40")
    t0 = time.time()
    S_user_full = similarities(R_full)
    t_user_sim = time.time() - t0
    print(f"user-user similarities on train_full took {t_user_sim:.1f}s")

    t0 = time.time()
    sim_user_best = discount(S_user_full["mcos"], S_user_full["co"], 20)
    model_user_best = UserCF(R_full, sim_user_best, centered=True)
    res_user = evaluate(data["test"], tu, model_user_best, [40])
    t_user_pred = time.time() - t0
    user_metrics = metrics(res_user, "pred_k40")
    print(f"user-based prediction on E took {t_user_pred:.2f}s")
    print(user_metrics)
    res_user.to_csv(OUT / "user_best_predictions.csv", index=False)

    user_pred_map = res_user.set_index(["user", "item"])["pred_k40"]
    item_best_col = f"pred_b{best_beta}_k{best_k}"

    comp = test_pairs_df[["user", "item", "actual", item_best_col]].copy()
    comp = comp.rename(columns={item_best_col: "pred_item"})
    comp["pred_user"] = [user_pred_map.get((u, i), np.nan)
                         for u, i in zip(comp["user"], comp["item"])]
    comp["err_item"] = (comp["pred_item"] - comp["actual"]).abs()
    comp["err_user"] = (comp["pred_user"] - comp["actual"]).abs()
    comp["abs_pred_diff"] = (comp["pred_item"] - comp["pred_user"]).abs()
    comp.to_csv(OUT / "case1_item_vs_user_predictions.csv", index=False)

    def m_from_cols(df, cols):
        rows_ = []
        E = len(df)
        for c in cols:
            ok = df[c].notna()
            err = df.loc[ok, c] - df.loc[ok, "actual"]
            rows_.append({
                "method": c,
                "MAE": float(err.abs().mean()) if ok.any() else np.nan,
                "RMSE": float(np.sqrt((err ** 2).mean())) if ok.any() else np.nan,
                "coverage": 100.0 * ok.sum() / E if E else np.nan,
                "N": int(ok.sum()), "E": int(E),
            })
        return pd.DataFrame(rows_)

    m_all = m_from_cols(comp, ["pred_item", "pred_user"])
    m_all["subset"] = "all_E_689"
    common_mask = comp["pred_item"].notna() & comp["pred_user"].notna()
    comp_common = comp.loc[common_mask].copy()
    m_common = m_from_cols(comp_common, ["pred_item", "pred_user"])
    m_common["subset"] = f"common_predicted_{int(common_mask.sum())}"
    comp_metrics = pd.concat([m_all, m_common], ignore_index=True)
    comp_metrics.to_csv(OUT / "case1_metrics_item_vs_user.csv", index=False)
    print("\nItem-based vs user-based on identical E:")
    print(comp_metrics.round(4).to_string(index=False))

    title("Case study 1: substantially different item vs user predictions")
    diff_df = comp[comp["pred_item"].notna() & comp["pred_user"].notna()].copy()
    big = diff_df.sort_values("abs_pred_diff", ascending=False).head(25).copy()
    big["user_mean_train"] = big["user"].map(pd.Series(mu_full, index=np.arange(n_users)))
    big["item_train_count"] = big["item"].map(pd.Series(item_train_count, index=np.arange(n_items)))
    big["item_mean_train"] = big["item"].map(pd.Series(item_mean, index=np.arange(n_items)))
    big.to_csv(OUT / "case1_substantially_different_predictions.csv", index=False)
    print(big[["user", "item", "actual", "pred_item", "pred_user",
               "abs_pred_diff", "err_item", "err_user",
               "user_mean_train", "item_mean_train", "item_train_count"]].round(3).to_string(index=False))

    title("Case study 2: item neighbor top-10 replacement after discounting (20 target items)")
    rep_rows = []
    for i in target_items:
        a, b = sim_full.indptr[i], sim_full.indptr[i + 1]
        if b <= a:
            continue
        cols = sim_full.indices[a:b]
        vals = sim_full.data[a:b].astype(np.float64)
        co_vals = co_full.data[a:b].astype(np.float64)
        base_pos = np.argsort(-vals)[:10]
        base_set = set(cols[base_pos].tolist())
        for beta in [5, 10, 20, 40]:
            sv = vals * np.minimum(co_vals, beta) / float(beta)
            pos = np.argsort(-sv)[:10]
            after_set = set(cols[pos].tolist())
            replaced_pct = 100.0 * (1 - len(base_set & after_set) / max(1, len(base_set)))
            rep_rows.append({"target_item": i, "beta": beta, "replaced_pct": replaced_pct})
    rep_df = pd.DataFrame(rep_rows)
    rep_summary = rep_df.groupby("beta")["replaced_pct"].mean().reset_index()
    rep_summary.to_csv(OUT / "case2_item_neighbor_replacement.csv", index=False)
    print(rep_summary.round(2).to_string(index=False))

    title("Case study 2: item discounting effectiveness by item popularity (validation set)")
    val_best_beta = None if best_beta == 0 else best_beta
    t0 = time.time()
    val_pairs_df, _ = item_cf_eval(data["val"], all_users, R_sub, sim_sub, co_sub, mu_sub,
                                   betas=[None, val_best_beta], ks=[best_k],
                                   n_items=n_items, store_pairs=True)
    print(f"validation detail pass took {time.time() - t0:.1f}s, rows={len(val_pairs_df)}")

    col_none = f"pred_b0_k{best_k}"
    col_best = f"pred_b{0 if val_best_beta is None else val_best_beta}_k{best_k}"
    val_pairs_df["item_train_count"] = val_pairs_df["item"].map(
        pd.Series(item_train_count, index=np.arange(n_items)))
    val_pairs_df["err_none"] = (val_pairs_df[col_none] - val_pairs_df["actual"]).abs()
    val_pairs_df["err_best"] = (val_pairs_df[col_best] - val_pairs_df["actual"]).abs()
    vp = val_pairs_df.dropna(subset=[col_none, col_best]).copy()
    if len(vp) >= 4:
        try:
            vp["popularity_bucket"] = pd.qcut(vp["item_train_count"], q=4,
                                              labels=["Q1_infrequent", "Q2", "Q3", "Q4_popular"],
                                              duplicates="drop")
        except ValueError:
            vp["popularity_bucket"] = "all"
    else:
        vp["popularity_bucket"] = "all"

    pop_rows = []
    for bucket, g in vp.groupby("popularity_bucket", observed=True):
        pop_rows.append({
            "popularity_bucket": str(bucket),
            "N": len(g),
            "mean_train_count": float(g["item_train_count"].mean()),
            "MAE_no_discount": float(g["err_none"].mean()),
            "MAE_discounted": float(g["err_best"].mean()),
            "improvement_MAE": float(g["err_none"].mean() - g["err_best"].mean()),
        })
    pop_df = pd.DataFrame(pop_rows)
    pop_df.to_csv(OUT / "case2_discount_by_popularity_validation.csv", index=False)
    print(pop_df.round(4).to_string(index=False))

    title("Q2.10 search: high adjusted cosine with substantially different item averages")
    q210_rows = []
    for i in range(n_items):
        a, b = sim_full.indptr[i], sim_full.indptr[i + 1]
        if b <= a:
            continue
        cols = sim_full.indices[a:b]
        vals = sim_full.data[a:b]
        co_vals = co_full.data[a:b]
        keep = (cols > i) & (vals > 0.5) & (co_vals >= 10)
        if not keep.any():
            continue
        for j, s, c in zip(cols[keep], vals[keep], co_vals[keep]):
            mi, mj = item_mean[i], item_mean[j]
            if np.isfinite(mi) and np.isfinite(mj) and abs(mi - mj) >= 0.8:
                q210_rows.append({
                    "item_i": int(i), "item_j": int(j),
                    "sim_adj": float(s), "co_raters": int(c),
                    "mean_i": float(mi), "mean_j": float(mj),
                    "mean_diff": float(abs(mi - mj)),
                    "count_i": int(item_train_count[i]),
                    "count_j": int(item_train_count[j]),
                })
    q210_df = pd.DataFrame(q210_rows)
    if len(q210_df):
        q210_df = q210_df.sort_values(["sim_adj", "mean_diff"], ascending=False).head(20)
    q210_df.to_csv(OUT / "q2_10_high_sim_different_mean.csv", index=False)
    print(q210_df.head(10).to_string(index=False) if len(q210_df) else "No pair found with thresholds.")

    cost = {
        "n_users": int(n_users),
        "n_items": int(n_items),
        "item_sim_nnz_train_sub": int(sim_sub.nnz),
        "item_sim_nnz_train_full": int(sim_full.nnz),
        "item_sim_time_sub_s": float(t_item_sub),
        "item_sim_time_full_s": float(t_item_full),
        "item_pred_time_E_s": float(t_item_pred),
        "user_sim_time_full_s": float(t_user_sim),
        "user_pred_time_E_s": float(t_user_pred),
    }
    (OUT / "computational_cost.json").write_text(json.dumps(cost, indent=2))
    print("\nComputational cost:")
    print(json.dumps(cost, indent=2))

    best_cfg = {
        "item_based": {
            "similarity": "adjusted_cosine",
            "beta": best_beta if best_beta != 0 else None,
            "beta_int": int(best_beta),
            "k": int(best_k),
            "val_MAE": float(win_item["MAE"]),
            "val_RMSE": float(win_item["RMSE"]),
            "val_coverage": float(win_item["coverage"]),
        },
        "user_based_track_c": {
            "similarity": "mcos",
            "beta": 20,
            "k": 40,
            "metrics_on_E": user_metrics,
        },
        "comparison_on_E": comp_metrics.to_dict(orient="records"),
    }
    (OUT / "best_config_item_based.json").write_text(json.dumps(best_cfg, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k_plot in [K_MAIN, best_k]:
        d = val_tab[val_tab["k"] == k_plot].sort_values("beta")
        ax[0].plot(d["beta"], d["MAE"], marker="o", label=f"k={k_plot}")
        ax[1].plot(d["beta"], d["RMSE"], marker="o", label=f"k={k_plot}")
        ax[2].plot(d["beta"], d["coverage"], marker="o", label=f"k={k_plot}")
    for a_, t_, yl in zip(ax,
                          ["Validation MAE vs beta (item-based)",
                           "Validation RMSE vs beta (item-based)",
                           "Coverage vs beta (item-based)"],
                          ["MAE", "RMSE", "Coverage (%)"]):
        a_.set_title(t_)
        a_.set_xlabel("beta (0 = no discounting)")
        a_.set_ylabel(yl)
        a_.grid(alpha=.3)
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_item_beta_effect.png", dpi=130)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for b_plot in [0, best_beta]:
        d = val_tab[val_tab["beta"] == b_plot].sort_values("k")
        ax[0].plot(d["k"], d["MAE"], marker="o", label=f"beta={b_plot}")
        ax[1].plot(d["k"], d["coverage"], marker="o", label=f"beta={b_plot}")
    ax[0].set_title("Validation MAE vs k (item-based)")
    ax[1].set_title("Validation coverage vs k (item-based)")
    for a_, yl in zip(ax, ["MAE", "Coverage (%)"]):
        a_.set_xlabel("k")
        a_.set_ylabel(yl)
        a_.set_xticks(KS)
        a_.grid(alpha=.3)
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_item_k_effect.png", dpi=130)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(rep_summary["beta"], rep_summary["replaced_pct"], marker="o")
    plt.title("Top-10 item neighbor replacement after discounting (20 target items)")
    plt.xlabel("beta")
    plt.ylabel("% replaced")
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(OUT / "fig_top10_replacement_vs_beta.png", dpi=130)
    plt.close()

    if len(pop_df):
        plt.figure(figsize=(8, 4))
        x = np.arange(len(pop_df))
        w = 0.35
        plt.bar(x - w/2, pop_df["MAE_no_discount"], width=w, label="no discount")
        plt.bar(x + w/2, pop_df["MAE_discounted"], width=w, label=f"beta={best_beta}")
        plt.xticks(x, pop_df["popularity_bucket"], rotation=20)
        plt.ylabel("Validation MAE")
        plt.title("Item discounting effect by item popularity bucket")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "fig_popularity_discount_effect.png", dpi=130)
        plt.close()

    print(f"\nAll Track D outputs written to: {OUT}")
    print(f"Total runtime: {time.time() - t_global:.1f}s")


if __name__ == "__main__":
    main()