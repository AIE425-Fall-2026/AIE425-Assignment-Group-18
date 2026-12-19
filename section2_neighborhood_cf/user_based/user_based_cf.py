# Name: Peter Abdelmasih    Student ID: 223106175


import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "utils"))
from data_prep import load, SEED                      # noqa: E402
from cf_utils import (build_matrix, similarities, discount, top_neighbors,   # noqa: E402
                      UserCF, evaluate, metrics, user_means)

OUT = ROOT / "results" / "section2_user_based"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = {"raw": "Raw cosine", "mcos": "Mean-centered cosine", "pearson": "Pearson"}
CENTERED = {"raw": False, "mcos": True, "pearson": True}
BETAS = [None, 5, 10, 20, 40]          # None = no discounting
KS = [5, 10, 20, 40]
K_MAIN = 10

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def title(t):
    print("\n" + "=" * 90 + "\n" + t + "\n" + "=" * 90)


def run_config(df, users, R, S, method, beta, ks):
    """Predictions for the ratings of `users` in df, with the given method / beta."""
    sim = discount(S[method], S["co"], beta)
    model = UserCF(R, sim, CENTERED[method])
    return evaluate(df, users, model, ks)


def best_by_validation(table):
    """Selection rule: smallest MAE among the configurations whose coverage is within
    2 percentage points of the best coverage (so we do not reward a method just for
    predicting fewer, easier ratings)."""
    ok = table[table["coverage"] >= table["coverage"].max() - 2.0]
    return ok.sort_values("MAE").iloc[0]


def main():
    data, n_users, n_items = load()
    targets = data["targets"]
    tu = targets["user"].tolist()
    all_users = range(n_users)

    R_sub = build_matrix(data["train_sub"], n_users, n_items)      # used while choosing parameters
    R_full = build_matrix(data["train_full"], n_users, n_items)    # used for the final test
    mu_full = user_means(R_full)

    t0 = time.time()
    S_sub = similarities(R_sub)
    S_full = similarities(R_full)
    print(f"similarity matrices (2 x 3 measures, {n_users} users) took {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------ overlap info
    title("Overlap of the eligible pairs (target users x all other users, train_full)")
    co_t = S_full["co"][tu]
    pairs = co_t[co_t >= 2]
    print("eligible pairs (co-rated >= 2):", len(pairs))
    print("percentiles of co-rated items (50/75/90/99/max):",
          np.percentile(pairs, [50, 75, 90, 99, 100]))
    for b in BETAS[1:]:
        print(f"  beta={b:>2}: {100 * (pairs >= b).mean():.2f}% of the eligible pairs have co >= beta")

    # ================================================================== CASE STUDY 1
    title("CASE STUDY 1 - similarity ranking reversal (train_full -> test, k=10, no discount)")
    nb = {m: {u: top_neighbors(S_full[m][u], K_MAIN) for u in tu} for m in METHODS}

    rows = []
    for u in tu:
        a, b, c = (set(nb[m][u]) for m in ["raw", "mcos", "pearson"])
        rows.append({"user": u, "activity": targets.set_index("user").loc[u, "activity"],
                     "raw_vs_mcos": len(a & b), "raw_vs_pearson": len(a & c), "mcos_vs_pearson": len(b & c),
                     "same_top1_raw_mcos": nb["raw"][u][0] == nb["mcos"][u][0] if len(nb["raw"][u]) and len(nb["mcos"][u]) else False,
                     "same_top1_mcos_pearson": nb["mcos"][u][0] == nb["pearson"][u][0] if len(nb["mcos"][u]) and len(nb["pearson"][u]) else False,
                     "n_pos_raw": len(nb["raw"][u]), "n_pos_mcos": len(nb["mcos"][u]), "n_pos_pearson": len(nb["pearson"][u])})
    ov = pd.DataFrame(rows)
    ov["avg_overlap"] = ov[["raw_vs_mcos", "raw_vs_pearson", "mcos_vs_pearson"]].mean(axis=1)
    print(ov.to_string(index=False))
    print("\nmean overlap of the top-10 lists (out of 10):")
    print(ov[["raw_vs_mcos", "raw_vs_pearson", "mcos_vs_pearson"]].mean().round(2).to_string())
    ov.to_csv(OUT / "case1_neighbor_overlap.csv", index=False)

    changed = ov.sort_values("avg_overlap").head(5)
    print("\nFive target users whose neighbours change the most between methods:")
    print(changed[["user", "activity", "raw_vs_mcos", "raw_vs_pearson", "mcos_vs_pearson"]].to_string(index=False))

    def show_pair(u, v):
        """Print the co-rated ratings and the three similarity calculations for one pair."""
        Ru, Rv = R_full[u].toarray().ravel(), R_full[v].toarray().ravel()
        c = (Ru > 0) & (Rv > 0)
        a, b = Ru[c], Rv[c]
        print(f"  pair (user {u}, user {v}) - {c.sum()} co-rated items")
        print("    r_u      :", a)
        print("    r_v      :", b)
        print(f"    mean_u={mu_full[u]:.4f} mean_v={mu_full[v]:.4f}  (means over ALL train ratings)")
        ac, bc = a - mu_full[u], b - mu_full[v]
        print("    r_u-mean :", np.round(ac, 3))
        print("    r_v-mean :", np.round(bc, 3))
        raw = a @ b / np.sqrt((a * a).sum() * (b * b).sum())
        mc = ac @ bc / np.sqrt((ac * ac).sum() * (bc * bc).sum())
        pa, pb = a - a.mean(), b - b.mean()
        pe = pa @ pb / np.sqrt((pa * pa).sum() * (pb * pb).sum()) if (pa * pa).sum() > 0 and (pb * pb).sum() > 0 else np.nan
        print(f"    raw cosine = {raw:.4f}   mean-centered cosine = {mc:.4f}   Pearson (co-rated means {a.mean():.3f}/{b.mean():.3f}) = {pe:.4f}")
        print(f"    matrix values: {S_full['raw'][u, v]:.4f} / {S_full['mcos'][u, v]:.4f} / {S_full['pearson'][u, v]:.4f}")

    print("\nDetailed examples (2 users, top-3 neighbours of each method):")
    for u in changed["user"].tolist()[:2]:
        print(f"\n### target user {u}")
        for m in METHODS:
            print(f"  {METHODS[m]} top-3 neighbours:", [(int(v), round(float(S_full[m][u, v]), 4), int(S_full['co'][u, v])) for v in nb[m][u][:3]])
        shown = []
        for m in METHODS:
            for v in nb[m][u][:1]:
                if v not in shown:
                    shown.append(v)
        for v in shown:
            show_pair(u, int(v))

    # predictions for the three methods on the target users' test ratings
    res1 = {}
    mt = []
    for m in METHODS:
        t = time.time()
        res1[m] = run_config(data["test"], tu, R_full, S_full, m, None, [K_MAIN])
        el = time.time() - t
        r = metrics(res1[m], f"pred_k{K_MAIN}")
        r.update({"method": METHODS[m], "predict_time_s": el})
        mt.append(r)
    t1 = pd.DataFrame(mt)[["method", "MAE", "RMSE", "coverage", "N", "E", "predict_time_s"]]
    print("\nTest results on the 30 target users (k=10, no discounting):")
    print(t1.round(4).to_string(index=False))
    t1.to_csv(OUT / "case1_test_metrics.csv", index=False)

    # same methods but only on pairs that all three could predict (fair comparison)
    both = pd.concat([res1[m][f"pred_k{K_MAIN}"].rename(m) for m in METHODS], axis=1)
    common = both.notna().all(axis=1)
    act = res1["raw"]["actual"]
    print(f"\nOn the {int(common.sum())} pairs predicted by all three methods:")
    for m in METHODS:
        e = (both.loc[common, m] - act[common])
        print(f"  {METHODS[m]:<22} MAE={e.abs().mean():.4f}  RMSE={np.sqrt((e ** 2).mean()):.4f}")

    # ------------------------------------------------------------------ Questions 2.1 - 2.3
    title("Q2.1  cosine close to +1 but Pearson strongly negative")
    a_ = np.array([5., 4.])
    b_ = np.array([4., 5.])
    print("toy example: u=(5,4) v=(4,5) -> cosine =", round(a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_), 4),
          " Pearson =", round(np.corrcoef(a_, b_)[0, 1], 4))
    a_ = np.array([5., 5., 4., 4., 5., 4.])
    b_ = np.array([4., 4., 5., 5., 4., 5.])
    print("6 items: u=", a_, "v=", b_, "-> cosine =", round(a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_), 4),
          " Pearson =", round(np.corrcoef(a_, b_)[0, 1], 4))
    cand = np.argwhere((S_full["raw"] >= 0.95) & (S_full["pearson"] <= -0.5) & (S_full["co"] >= 5))
    cand = cand[cand[:, 0] < cand[:, 1]]
    print("pairs in the real data with co>=5, raw cosine>=0.95 and Pearson<=-0.5:", len(cand))
    if len(cand):
        best = cand[np.argmax(S_full["co"][cand[:, 0], cand[:, 1]])]
        show_pair(int(best[0]), int(best[1]))

    title("Q2.2  does mean-centering always help?")
    cmp_ = res1["raw"][["user", "item", "actual"]].copy()
    for m in METHODS:
        cmp_[m] = both[m]
    cc = cmp_[common]
    per_user = cc.groupby("user").apply(lambda g: pd.Series({
        "n": len(g),
        "MAE_raw": (g["raw"] - g["actual"]).abs().mean(),
        "MAE_mcos": (g["mcos"] - g["actual"]).abs().mean(),
        "MAE_pearson": (g["pearson"] - g["actual"]).abs().mean()}), include_groups=False)
    per_user["raw_beats_mcos"] = per_user["MAE_raw"] < per_user["MAE_mcos"]
    print(per_user.round(4).to_string())
    print("users where raw cosine has lower MAE than mean-centered cosine:",
          int(per_user["raw_beats_mcos"].sum()), "of", len(per_user))
    per_user.to_csv(OUT / "q2_2_per_user_mae.csv")

    title("Q2.3  ranking changes but the prediction does not")
    # toy: target mean 3.0; two neighbours rate the item 4 with the same mean (3.5)
    print("neighbour A: sim 0.90 (measure 1) / 0.50 (measure 2), rating 4, mean 3.5")
    print("neighbour B: sim 0.60 (measure 1) / 0.80 (measure 2), rating 4, mean 3.5")
    for s1, s2, name in [(0.9, 0.6, "measure 1 (A first)"), (0.5, 0.8, "measure 2 (B first)")]:
        w = np.array([s1, s2])
        print(f"  {name}: prediction = 3.0 + sum(w*(4-3.5))/sum(w) = {3.0 + (w * 0.5).sum() / w.sum():.4f}")

    # ================================================================== CASE STUDY 2
    title("CASE STUDY 2 - discount factor (selection on VALIDATION data, train_sub, all 3000 users)")
    val_rows, tgt_rows = [], []
    store_val = {}
    store_test = {}
    for m in METHODS:
        for b in BETAS:
            t = time.time()
            rv = run_config(data["val"], all_users, R_sub, S_sub, m, b, KS)
            tv = time.time() - t
            store_val[(m, b)] = rv
            for k in KS:
                r = metrics(rv, f"pred_k{k}")
                r.update({"method": m, "beta": 0 if b is None else b, "k": k, "time_s": tv})
                val_rows.append(r)
            rt = run_config(data["test"], tu, R_full, S_full, m, b, KS)
            store_test[(m, b)] = rt
            for k in KS:
                r = metrics(rt, f"pred_k{k}")
                r.update({"method": m, "beta": 0 if b is None else b, "k": k})
                tgt_rows.append(r)
    val_tab = pd.DataFrame(val_rows)
    tgt_tab = pd.DataFrame(tgt_rows)
    val_tab.to_csv(OUT / "validation_all_configs.csv", index=False)
    tgt_tab.to_csv(OUT / "test_targets_all_configs.csv", index=False)

    v10 = val_tab[val_tab["k"] == K_MAIN]
    print("Validation (k=10):  beta=0 means no discounting")
    print(v10[["method", "beta", "MAE", "RMSE", "coverage"]].round(4).to_string(index=False))

    best_beta = {}
    for m in METHODS:
        row = best_by_validation(v10[v10["method"] == m])
        best_beta[m] = int(row["beta"])
        print(f"best beta for {METHODS[m]}: {best_beta[m]}  (val MAE {row['MAE']:.4f}, coverage {row['coverage']:.2f}%)")

    # neighbours replaced after discounting (target users, train_full)
    print("\n% of the top-10 neighbours replaced after discounting (30 target users, train_full):")
    rep = []
    for m in METHODS:
        for b in BETAS[1:]:
            sim_d = discount(S_full[m], S_full["co"], b)
            r = []
            for u in tu:
                before = set(nb[m][u])
                after = set(top_neighbors(sim_d[u], K_MAIN))
                r.append(100 * (1 - len(before & after) / max(1, len(before))))
            rep.append({"method": METHODS[m], "beta": b, "replaced_%": np.mean(r)})
    rep = pd.DataFrame(rep)
    print(rep.pivot(index="method", columns="beta", values="replaced_%").round(1).to_string())
    rep.to_csv(OUT / "case2_neighbors_replaced.csv", index=False)

    print("\nTest results on the target users (k=10):")
    print(tgt_tab[tgt_tab["k"] == K_MAIN][["method", "beta", "MAE", "RMSE", "coverage"]].round(4).to_string(index=False))

    # examples where discounting helps / hurts (target users, test, per rating, best beta of each method)
    print("\nExamples where discounting changes the error (k=10, beta = best beta of the method):")
    ex = []
    for m in METHODS:
        b = best_beta[m]
        a = store_test[(m, None)]
        d = store_test[(m, b)]
        j = a.merge(d, on=["user", "item", "actual"], suffixes=("_before", "_after"))
        j = j.dropna(subset=[f"pred_k{K_MAIN}_before", f"pred_k{K_MAIN}_after"])
        j["err_before"] = (j[f"pred_k{K_MAIN}_before"] - j["actual"]).abs()
        j["err_after"] = (j[f"pred_k{K_MAIN}_after"] - j["actual"]).abs()
        j["gain"] = j["err_before"] - j["err_after"]
        j["method"] = METHODS[m]
        j["beta"] = b
        ex.append(j)
        print(f"\n{METHODS[m]} (beta={b}): improved {int((j['gain'] > 1e-9).sum())}, worse {int((j['gain'] < -1e-9).sum())}, "
              f"same {int((j['gain'].abs() <= 1e-9).sum())} out of {len(j)} ratings")
        cols = ["user", "item", "actual", f"pred_k{K_MAIN}_before", f"pred_k{K_MAIN}_after", "err_before", "err_after"]
        print(" best 2 improvements:\n", j.sort_values("gain", ascending=False).head(2)[cols].round(3).to_string(index=False))
        print(" worst 2:\n", j.sort_values("gain").head(2)[cols].round(3).to_string(index=False))
    pd.concat(ex).to_csv(OUT / "case2_discount_examples.csv", index=False)

    # negative / undefined similarities
    print("\nNegative and undefined similarities (train_full, eligible = co>=2):")
    for m in METHODS:
        x = S_full[m]
        defined = np.isfinite(x)
        print(f"  {METHODS[m]:<22} defined {100 * defined.mean():.1f}% of all pairs, negative {100 * (x < 0).sum() / defined.sum():.1f}% of the defined ones")
    print("  Handling: a pair with co<2 or zero variance gets NaN (never 0) and is skipped; only positive similarities are used as neighbours.")
    # numerical example for Q2.4
    neg = np.argwhere((S_full["mcos"] < -0.8) & (S_full["co"] >= 2) & (S_full["co"] <= 5))
    if len(neg):
        u, v = neg[0]
        s0, c0 = S_full["mcos"][u, v], S_full["co"][u, v]
        print(f"  example for Q2.4: users ({u},{v}) mean-centered cosine {s0:.3f}, co-rated {int(c0)} -> after beta=10: {s0 * min(c0, 10) / 10:.3f}")

    # Q2.7: lower similarity becomes more influential after discounting
    print("\nQ2.7 search: neighbour A has the higher original similarity but fewer co-rated items than B")
    found = None
    for u in tu:
        # A = the best neighbour, B = the most similar neighbour that has at least 10 co-rated items
        order = top_neighbors(S_full["mcos"][u], n_users)
        A = order[0]
        big = [v for v in order if S_full["co"][u, v] >= 10]
        if not big:
            continue
        B = big[0]
        sA, sB = S_full["mcos"][u, A], S_full["mcos"][u, B]
        cA, cB = S_full["co"][u, A], S_full["co"][u, B]
        if sA > sB and cA < 10 and sA * min(cA, 10) / 10 < sB:
            found = (u, A, B, sA, sB, cA, cB)
            break
    if found:
        u, A, B, sA, sB, cA, cB = found
        print(f"  target {u}: A={A} sim={sA:.3f} co={int(cA)}  ->  DS={sA * min(cA, 10) / 10:.3f}")
        print(f"             B={B} sim={sB:.3f} co={int(cB)}  ->  DS={sB * min(cB, 10) / 10:.3f}   (beta=10)")

    # ================================================================== CASE STUDY 3
    title("CASE STUDY 3 - neighbourhood size (best beta of each method)")
    rows = []
    for m in METHODS:
        for k in KS:
            rv = val_tab[(val_tab["method"] == m) & (val_tab["beta"] == best_beta[m]) & (val_tab["k"] == k)].iloc[0]
            rt = tgt_tab[(tgt_tab["method"] == m) & (tgt_tab["beta"] == best_beta[m]) & (tgt_tab["k"] == k)].iloc[0]
            rows.append({"method": METHODS[m], "beta": best_beta[m], "k": k,
                         "val_MAE": rv["MAE"], "val_RMSE": rv["RMSE"], "val_cov": rv["coverage"],
                         "test_MAE": rt["MAE"], "test_RMSE": rt["RMSE"], "test_cov": rt["coverage"]})
    k_tab = pd.DataFrame(rows)
    print(k_tab.round(4).to_string(index=False))
    k_tab.to_csv(OUT / "case3_neighborhood_size.csv", index=False)

    # users for whom a bigger k hurts (mean-centered cosine, target users, test)
    mm = "mcos"
    rt = store_test[(mm, best_beta[mm])]
    pu = rt.groupby("user").apply(lambda g: pd.Series(
        {f"MAE_k{k}": (g[f"pred_k{k}"] - g["actual"]).abs().mean() for k in KS}), include_groups=False)
    pu["worse_5_to_40"] = pu["MAE_k40"] > pu["MAE_k5"]
    print(f"\nMean-centered cosine, beta={best_beta[mm]}: target users whose MAE gets worse from k=5 to k=40: "
          f"{int(pu['worse_5_to_40'].sum())} of {len(pu)}")
    print(pu[pu["worse_5_to_40"]].round(3).to_string())
    pu.to_csv(OUT / "case3_per_user_mae.csv")

    # does a bigger k really give more evidence? (average number of neighbours that can be used per prediction)
    print("\nAverage number of neighbours really used per prediction (mean-centered cosine, beta best, target test pairs):")
    sim_b = discount(S_full[mm], S_full["co"], best_beta[mm])
    csc = R_full.tocsc()
    avail = []
    for u, i in zip(rt["user"], rt["item"]):
        rows_ = csc.indices[csc.indptr[i]:csc.indptr[i + 1]]
        s = np.nan_to_num(sim_b[u][rows_])
        avail.append(int((s > 0).sum()))
    avail = np.array(avail)
    for k in KS:
        print(f"  k={k:>2}: mean used = {np.minimum(avail, k).mean():.2f}   share of predictions with fewer than k neighbours = {100 * (avail < k).mean():.1f}%")
    print(f"  (pairs with 0 usable neighbours: {100 * (avail == 0).mean():.1f}%, median usable neighbours: {np.median(avail):.0f})")

    # ------------------------------------------------------------------ final recommendation
    title("Recommendation (validation, all users)")
    best_rows = []
    for m in METHODS:
        for k in KS:
            rv = val_tab[(val_tab["method"] == m) & (val_tab["beta"] == best_beta[m]) & (val_tab["k"] == k)].iloc[0]
            best_rows.append(rv)
    best_df = pd.DataFrame(best_rows)
    win = best_by_validation(best_df)
    print(best_df[["method", "beta", "k", "MAE", "RMSE", "coverage"]].round(4).to_string(index=False))
    print(f"\nOverall best: {METHODS[win['method']]}, beta={int(win['beta'])}, k={int(win['k'])}")

    cfg = {"overall": {"method": win["method"], "beta": int(win["beta"]), "k": int(win["k"])},
           "per_method": {}}
    for m in METHODS:
        sub = best_df[best_df["method"] == m]
        w = best_by_validation(sub)
        cfg["per_method"][m] = {"beta": int(w["beta"]), "k": int(w["k"]),
                                "val_MAE": float(w["MAE"]), "val_coverage": float(w["coverage"])}
    with open(OUT / "best_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(json.dumps(cfg, indent=2))

    # ------------------------------------------------------------------ plots
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for m in METHODS:
        d = v10[v10["method"] == m].sort_values("beta")
        ax[0].plot(d["beta"], d["MAE"], marker="o", label=METHODS[m])
        ax[1].plot(d["beta"], d["RMSE"], marker="o", label=METHODS[m])
        ax[2].plot(d["beta"], d["coverage"], marker="o", label=METHODS[m])
    for a_, t_, yl in zip(ax, ["Validation MAE vs beta (k=10)", "Validation RMSE vs beta (k=10)", "Coverage vs beta (k=10)"], ["MAE", "RMSE", "Coverage (%)"]):
        a_.set_title(t_)
        a_.set_xlabel("beta (0 = no discounting)")
        a_.set_ylabel(yl)
        a_.grid(alpha=.3)
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_beta_effect.png", dpi=130)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m in METHODS:
        d = k_tab[k_tab["method"] == METHODS[m]]
        ax[0].plot(d["k"], d["val_MAE"], marker="o", label=f"{METHODS[m]} (beta={best_beta[m]})")
        ax[1].plot(d["k"], d["val_cov"], marker="o", label=METHODS[m])
    ax[0].set_title("Validation MAE vs neighbourhood size k")
    ax[1].set_title("Validation coverage vs k")
    for a_, yl in zip(ax, ["MAE", "Coverage (%)"]):
        a_.set_xlabel("k")
        a_.set_ylabel(yl)
        a_.set_xticks(KS)
        a_.grid(alpha=.3)
    ax[0].legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig_k_effect.png", dpi=130)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.hist(np.clip(pairs, 0, 60), bins=60, color="steelblue")
    plt.title("Co-rated items per eligible pair (target users)")
    plt.xlabel("number of co-rated items (clipped at 60)")
    plt.ylabel("pairs")
    plt.yscale("log")
    plt.tight_layout()
    plt.savefig(OUT / "fig_overlap_hist.png", dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
