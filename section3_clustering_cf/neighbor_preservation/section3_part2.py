"""
Track B: Section 3 Part 2 - The Missing Neighbor Problem
Name: Mohamed saad
Student ID: 223105175
"""

import argparse
import json
import sys
import time
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# ROOT DIRECTORY
# ============================================================

def find_root():
    p = Path(__file__).resolve().parent

    for cand in [p, *p.parents]:
        if (
            (cand / "utils" / "cf_utils.py").exists()
            and (cand / "utils" / "data_prep.py").exists()
        ):
            return cand

    raise RuntimeError(
        "Could not locate repo root containing utils/cf_utils.py"
    )


ROOT = find_root()
sys.path.insert(0, str(ROOT / "utils"))

from data_prep import load, SEED
from cf_utils import (
    build_matrix,
    similarities,
    discount,
    top_neighbors,
    UserCF,
    evaluate,
    metrics,
    user_means,
)


# ============================================================
# OUTPUT DIRECTORIES AND SETTINGS
# ============================================================

OUT = ROOT / "results" / "section3_neighbor_preservation"
OUT.mkdir(parents=True, exist_ok=True)

KMEANS_DIR = ROOT / "results" / "section3_kmeans"
KMEANS_DIR.mkdir(parents=True, exist_ok=True)

K_LIST = [5, 10, 15, 20, 30, 50]

CENTERED = {
    "raw": False,
    "mcos": True,
    "pearson": True
}

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)


def title(t):
    print("\n" + "=" * 100)
    print(t)
    print("=" * 100)


# ============================================================
# ENSURE K-MEANS OUTPUTS EXIST
# ============================================================

def ensure_kmeans_outputs():

    missing = [
        k for k in K_LIST
        if not (KMEANS_DIR / f"labels_K{k}.csv").exists()
    ]

    if not missing and (
        KMEANS_DIR / "kmeans_evaluation.csv"
    ).exists():
        return

    scripts = list(ROOT.rglob("kmeans_clustering.py"))

    if scripts:
        script = scripts[0]

        print(
            f"[INFO] Missing kmeans labels for K={missing}; "
            f"running {script}"
        )

        res = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT)
        )

        if (
            res.returncode == 0
            and all(
                (KMEANS_DIR / f"labels_K{k}.csv").exists()
                for k in K_LIST
            )
        ):
            return

    # Fallback implementation
    print(
        "[INFO] Running built-in fallback K-means "
        "on training features..."
    )

    train_path = ROOT / "results" / "data" / "train_full.csv"

    df = pd.read_csv(train_path)

    g = df.groupby("user_id")["rating"]

    stats = pd.DataFrame({
        "mean": g.mean(),
        "count": g.count(),
        "std": g.std(ddof=0).fillna(0.0),
    }).sort_index()

    user_ids = stats.index.astype(int).values

    raw = np.column_stack([
        stats["mean"].values,
        np.log1p(stats["count"].values),
        stats["std"].values,
    ])

    m = len(user_ids)

    mu = raw.mean(axis=0)
    sd = raw.std(axis=0)
    sd[sd == 0] = 1.0

    pts = (raw - mu) / sd

    D2_all = (
        (pts[:, None, :] - pts[None, :, :]) ** 2
    ).sum(axis=2)

    D_all = np.sqrt(np.maximum(D2_all, 0.0))

    eval_rows = []

    for K in K_LIST:

        rng = np.random.default_rng(SEED + K)

        centroids = pts[
            rng.choice(m, size=K, replace=False)
        ].copy()

        labels = np.full(m, -1, dtype=int)

        for it in range(1, 101):

            D = (
                (pts[:, None, :] - centroids[None, :, :]) ** 2
            ).sum(axis=2)

            new_labels = D.argmin(axis=1)

            if np.array_equal(new_labels, labels):
                break

            labels = new_labels

            for c in range(K):

                mask = labels == c

                if mask.any():
                    centroids[c] = pts[mask].mean(axis=0)

                else:
                    far_idx = int(
                        np.argmax(D.min(axis=1))
                    )
                    centroids[c] = pts[far_idx]

        wcss = float(
            ((pts - centroids[labels]) ** 2).sum()
        )

        # Silhouette calculation
        sil_vals = []

        for i in range(m):

            own = labels[i]

            same = labels == own
            same[i] = False

            a = (
                D_all[i, same].mean()
                if same.any()
                else 0.0
            )

            b = np.inf

            for c in range(K):

                if c == own:
                    continue

                other = labels == c

                if other.any():
                    b = min(
                        b,
                        D_all[i, other].mean()
                    )

            if np.isfinite(b) and max(a, b) > 0:

                sil_vals.append(
                    (b - a) / max(a, b)
                )

        sil = (
            float(np.mean(sil_vals))
            if sil_vals else 0.0
        )

        pd.DataFrame({
            "user_id": user_ids,
            "cluster": labels
        }).to_csv(
            KMEANS_DIR / f"labels_K{K}.csv",
            index=False
        )

        prof = []

        for c in range(K):

            mask = labels == c

            if mask.any():

                prof.append({
                    "cluster": c,
                    "users": int(mask.sum()),
                    "mean_rating": float(
                        stats["mean"].values[mask].mean()
                    ),
                    "n_ratings": float(
                        stats["count"].values[mask].mean()
                    ),
                    "rating_std": float(
                        stats["std"].values[mask].mean()
                    ),
                })

        pd.DataFrame(prof).to_csv(
            KMEANS_DIR / f"cluster_profiles_K{K}.csv",
            index=False
        )

        sizes = pd.Series(labels).value_counts()

        eval_rows.append({
            "K": K,
            "WCSS": round(wcss, 2),
            "silhouette(all users)": round(sil, 4),
            "iterations": it,
            "smallest_cluster": int(sizes.min()),
            "largest_cluster": int(sizes.max()),
        })

        print(
            f"  fallback K={K}: "
            f"WCSS={wcss:.1f}, silhouette={sil:.4f}"
        )

    pd.DataFrame(eval_rows).to_csv(
        KMEANS_DIR / "kmeans_evaluation.csv",
        index=False
    )


# ============================================================
# LOAD K-MEANS LABELS
# ============================================================

def load_labels_for_K(K):

    df = pd.read_csv(
        KMEANS_DIR / f"labels_K{K}.csv"
    )

    return df


def pick_primary_K(cli_k=None):

    ev = pd.read_csv(
        KMEANS_DIR / "kmeans_evaluation.csv"
    )

    ev = ev.sort_values("K").reset_index(drop=True)

    sil_best_K = int(
        ev.loc[
            ev["silhouette(all users)"].idxmax(),
            "K"
        ]
    )

    wcss = ev["WCSS"].values
    ks = ev["K"].values

    if len(wcss) >= 3:

        elbow_K = int(
            ks[int(np.argmax(np.diff(wcss, 2))) + 1]
        )

    else:
        elbow_K = sil_best_K

    selected_file = KMEANS_DIR / "selected_K.txt"

    if cli_k is not None:
        return int(cli_k), sil_best_K, elbow_K, ev

    if selected_file.exists():

        try:
            return (
                int(selected_file.read_text().strip()),
                sil_best_K,
                elbow_K,
                ev
            )

        except Exception:
            pass

    return sil_best_K, sil_best_K, elbow_K, ev


# ============================================================
# NEIGHBOR PRESERVATION NP@10
# ============================================================

def compute_np10_table(
    labels,
    sim_disc,
    sim_undisc,
    tu
):

    rows = []

    for u in tu:

        u = int(u)

        top_d = top_neighbors(
            sim_disc[u], 10
        )

        top_u = top_neighbors(
            sim_undisc[u], 10
        )

        same_d = (
            labels[top_d] == labels[u]
            if len(top_d)
            else np.array([], dtype=bool)
        )

        same_u = (
            labels[top_u] == labels[u]
            if len(top_u)
            else np.array([], dtype=bool)
        )

        preserved = top_d[same_d].tolist()
        excluded = top_d[~same_d].tolist()

        rows.append({

            "user": u,

            "cluster": int(labels[u]),

            "n_global_top10": int(len(top_d)),

            "n_preserved_top10": int(same_d.sum()),

            "NP@10_fraction": float(
                same_d.sum() / 10.0
            ),

            "NP@10_pct": float(
                100.0 * same_d.sum() / 10.0
            ),

            "NP@10_undiscounted_pct": float(
                100.0 * same_u.sum() / 10.0
            ),

            "preserved_neighbors": " ".join(
                map(str, preserved)
            ),

            "excluded_neighbors": " ".join(
                map(str, excluded)
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# PER-USER ERROR TABLE
# ============================================================

def per_user_error_table(merged):

    rows = []

    for u, d in merged.groupby("user"):

        d = d.copy()

        both = d.dropna(
            subset=["pred_global", "pred_strict"]
        )

        mae_g = (
            d["pred_global"] - d["actual"]
        ).abs().mean()

        mae_s = (
            d["pred_strict"] - d["actual"]
        ).abs().mean()

        mae_gc = (
            (both["pred_global"] - both["actual"]).abs().mean()
            if len(both) else np.nan
        )

        mae_sc = (
            (both["pred_strict"] - both["actual"]).abs().mean()
            if len(both) else np.nan
        )

        rows.append({

            "user": int(u),

            "n_test_pairs": int(len(d)),

            "n_pred_global": int(
                d["pred_global"].notna().sum()
            ),

            "n_pred_strict": int(
                d["pred_strict"].notna().sum()
            ),

            "coverage_global_pct": (
                100.0 * d["pred_global"].notna().mean()
            ),

            "coverage_strict_pct": (
                100.0 * d["pred_strict"].notna().mean()
            ),

            "MAE_global": (
                float(mae_g)
                if pd.notna(mae_g) else np.nan
            ),

            "MAE_strict": (
                float(mae_s)
                if pd.notna(mae_s) else np.nan
            ),

            "MAE_global_common": (
                float(mae_gc)
                if pd.notna(mae_gc) else np.nan
            ),

            "MAE_strict_common": (
                float(mae_sc)
                if pd.notna(mae_sc) else np.nan
            ),

            "delta_MAE_common": (
                float(mae_sc - mae_gc)
                if pd.notna(mae_gc) and pd.notna(mae_sc)
                else np.nan
            ),
        })

    return pd.DataFrame(rows)


# ============================================================
# CLUSTER SIMILARITY TIME AND MEMORY
# ============================================================

def cluster_similarity_time_and_memory(
    R_full,
    labels,
    n_users
):

    t0 = time.perf_counter()

    dense_entries = 0
    within_pairs = 0

    for c in np.unique(labels):

        users_c = np.where(labels == c)[0]

        mc = len(users_c)

        if mc <= 1:
            continue

        _ = similarities(R_full[users_c])

        dense_entries += mc * mc

        within_pairs += mc * (mc - 1) // 2

    elapsed = time.perf_counter() - t0

    return elapsed, dense_entries, within_pairs


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--K",
        type=int,
        default=None,
        help=(
            "Primary clustering K "
            "(default: auto from silhouette/selected_K.txt)"
        )
    )

    args = ap.parse_args()

    t_start = time.perf_counter()

    ensure_kmeans_outputs()

    primary_K, sil_best_K, elbow_K, ev = pick_primary_K(
        args.K
    )

    print(
        f"K-means evaluation table:\n"
        f"{ev.to_string(index=False)}"
    )

    print(
        f"\nSilhouette-best K = {sil_best_K}; "
        f"elbow candidate K = {elbow_K}; "
        f"primary K used = {primary_K}"
    )

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    data, n_users, n_items = load()

    targets = data["targets"]

    tu = targets["user"].astype(int).tolist()

    m = n_users

    R_full = build_matrix(
        data["train_full"],
        n_users,
        n_items
    )

    # --------------------------------------------------------
    # GLOBAL WINNING CONFIGURATION
    # --------------------------------------------------------

    best_cfg_path = (
        ROOT
        / "results"
        / "section2_user_based"
        / "best_config.json"
    )

    if best_cfg_path.exists():

        cfg = json.loads(
            best_cfg_path.read_text()
        )

        overall = cfg["overall"]

        global_method = overall["method"]

        global_beta_int = int(overall["beta"])

        global_k = int(overall["k"])

    else:

        global_method = "mcos"
        global_beta_int = 20
        global_k = 40

    global_beta = (
        None if global_beta_int == 0
        else global_beta_int
    )

    centered = CENTERED[global_method]

    print(
        f"\nGlobal CF config used: "
        f"method={global_method}, "
        f"beta={global_beta}, "
        f"k={global_k}"
    )

    # --------------------------------------------------------
    # GLOBAL SIMILARITIES
    # --------------------------------------------------------

    t0 = time.perf_counter()

    S_full = similarities(R_full)

    t_global_sim = time.perf_counter() - t0

    print(
        f"Global user-user similarities computed "
        f"on train_full in {t_global_sim:.2f}s"
    )

    sim_disc = discount(
        S_full[global_method],
        S_full["co"],
        global_beta
    )

    sim_undisc = S_full[global_method]

    # --------------------------------------------------------
    # LOAD LABELS FOR ALL K
    # --------------------------------------------------------

    labels_by_K = {}

    for K in K_LIST:

        df_lab = load_labels_for_K(K)

        arr = np.full(
            n_users,
            -1,
            dtype=int
        )

        arr[
            df_lab["user_id"].values.astype(int)
        ] = (
            df_lab["cluster"].values.astype(int)
        )

        labels_by_K[K] = arr

    if primary_K not in labels_by_K:
        raise ValueError(
            f"Invalid K={primary_K}. "
            f"Available values: {K_LIST}"
        )

    labels = labels_by_K[primary_K]

    if (labels < 0).any():

        raise RuntimeError(
            "Some users have no cluster label for primary K."
        )

    # ========================================================
    # TASKS 1-4: GLOBAL TOP-10 AND NP@10
    # ========================================================

    title(
        "Tasks 1-4: Global top-10 neighbors "
        "and Neighbor Preservation NP@10"
    )

    np10_df = compute_np10_table(
        labels,
        sim_disc,
        sim_undisc,
        tu
    )

    np10_df.to_csv(
        OUT / "np10_per_target_user.csv",
        index=False
    )

    print(
        np10_df.to_string(index=False)
    )

    avg_np10_frac = float(
        np10_df["NP@10_fraction"].mean()
    )

    avg_np10_pct = float(
        np10_df["NP@10_pct"].mean()
    )

    avg_np10_undisc = float(
        np10_df["NP@10_undiscounted_pct"].mean()
    )

    total_preserved = int(
        np10_df["n_preserved_top10"].sum()
    )

    total_neighbors = int(
        np10_df["n_global_top10"].sum()
    )

    pooled_np10_pct = (
        100.0 * total_preserved
        / max(total_neighbors, 1)
    )

    print(
        f"\nAverage NP@10 across 30 target users: "
        f"{avg_np10_pct:.2f}% "
        f"(fraction {avg_np10_frac:.4f})"
    )

    print(
        f"Pooled NP@10 (all 300 neighbors): "
        f"{pooled_np10_pct:.2f}% "
        f"({total_preserved}/{total_neighbors})"
    )

    print(
        f"Average NP@10 (undiscounted global similarity): "
        f"{avg_np10_undisc:.2f}%"
    )

    # ========================================================
    # Q3.8: EFFECT OF K ON NP@10
    # ========================================================

    title(
        "Q3.8: Effect of number of clusters K "
        "on neighbor preservation"
    )

    q38_rows = []

    for K in K_LIST:

        lab = labels_by_K[K]

        df_k = compute_np10_table(
            lab,
            sim_disc,
            sim_undisc,
            tu
        )

        q38_rows.append({

            "K": K,

            "avg_NP@10_pct": float(
                df_k["NP@10_pct"].mean()
            ),

            "avg_NP@10_undisc_pct": float(
                df_k["NP@10_undiscounted_pct"].mean()
            ),

            "excluded_probability_pct": float(
                100.0 - df_k["NP@10_pct"].mean()
            ),

            "min_NP@10_pct": float(
                df_k["NP@10_pct"].min()
            ),

            "max_NP@10_pct": float(
                df_k["NP@10_pct"].max()
            ),
        })

    q38 = pd.DataFrame(q38_rows)

    q38.to_csv(
        OUT / "q3_8_np10_by_K.csv",
        index=False
    )

    print(
        q38.round(2).to_string(index=False)
    )

    # ========================================================
    # TASK 5: FIVE USERS WITH LOWEST NP@10
    # ========================================================

    title(
        "Task 5: Five target users with the lowest NP@10"
    )

    low5 = (
        np10_df
        .sort_values(
            ["NP@10_fraction", "user"]
        )
        .head(5)
        .copy()
    )

    low5.to_csv(
        OUT / "task5_lowest_np_users.csv",
        index=False
    )

    print(
        low5[
            [
                "user",
                "cluster",
                "n_preserved_top10",
                "NP@10_pct",
                "preserved_neighbors",
                "excluded_neighbors"
            ]
        ].to_string(index=False)
    )

    # ========================================================
    # TASK 6: GLOBAL VS STRICT CLUSTERING CF
    # ========================================================

    title(
        "Task 6: Global vs cluster-restricted predictions "
        "on E (all 30 targets)"
    )

    model_global = UserCF(
        R_full,
        sim_disc,
        centered=centered
    )

    t0 = time.perf_counter()

    res_global = evaluate(
        data["test"],
        tu,
        model_global,
        [global_k]
    )

    t_global_pred = time.perf_counter() - t0

    res_global = res_global.rename(
        columns={
            f"pred_k{global_k}": "pred_global"
        }
    )

    # Same-cluster restriction

    def allowed_same_cluster(lab):

        def fn(u):

            mask = lab == lab[u]

            mask[u] = False

            return mask

        return fn

    model_strict = UserCF(
        R_full,
        sim_disc,
        centered=centered
    )

    t0 = time.perf_counter()

    res_strict = evaluate(
        data["test"],
        tu,
        model_strict,
        [global_k],
        allowed_fn=allowed_same_cluster(labels)
    )

    t_strict_pred = time.perf_counter() - t0

    res_strict = res_strict.rename(
        columns={
            f"pred_k{global_k}": "pred_strict"
        }
    )

    merged = res_global.merge(
        res_strict,
        on=["user", "item", "actual"],
        how="outer"
    )

    merged.to_csv(
        OUT / "global_vs_strict_predictions_E.csv",
        index=False
    )

    met_global = metrics(
        res_global,
        "pred_global"
    )

    met_strict = metrics(
        res_strict,
        "pred_strict"
    )

    print(
        f"Global CF on E: "
        f"MAE={met_global['MAE']:.4f}, "
        f"RMSE={met_global['RMSE']:.4f}, "
        f"coverage={met_global['coverage']:.2f}% "
        f"({met_global['N']}/{met_global['E']}), "
        f"pred_time={t_global_pred:.3f}s"
    )

    print(
        f"Strict clustering CF on E: "
        f"MAE={met_strict['MAE']:.4f}, "
        f"RMSE={met_strict['RMSE']:.4f}, "
        f"coverage={met_strict['coverage']:.2f}% "
        f"({met_strict['N']}/{met_strict['E']}), "
        f"pred_time={t_strict_pred:.3f}s"
    )

    per_user = per_user_error_table(merged)

    per_user = per_user.merge(
        np10_df[
            [
                "user",
                "NP@10_fraction",
                "NP@10_pct",
                "NP@10_undiscounted_pct",
                "cluster"
            ]
        ],
        on="user",
        how="left"
    )

    per_user.to_csv(
        OUT / "per_user_global_vs_strict_metrics.csv",
        index=False
    )

    print(
        "\nPer-user metrics (all 30 target users):"
    )

    print(
        per_user.round(3).to_string(index=False)
    )

    # Detailed Task 6 for lowest 5

    title(
        "Task 6 detail: lowest 5 NP@10 users - "
        "global vs strict predictions and errors"
    )

    low5_set = set(
        low5["user"].tolist()
    )

    low5_pairs = merged[
        merged["user"].isin(low5_set)
    ].copy()

    low5_pairs["err_global"] = (
        low5_pairs["pred_global"]
        - low5_pairs["actual"]
    ).abs()

    low5_pairs["err_strict"] = (
        low5_pairs["pred_strict"]
        - low5_pairs["actual"]
    ).abs()

    low5_pairs["diff_pred"] = (
        low5_pairs["pred_strict"]
        - low5_pairs["pred_global"]
    )

    low5_pairs.to_csv(
        OUT / "task6_lowest_np_pairs_predictions.csv",
        index=False
    )

    for u in low5["user"].tolist():

        d = low5_pairs[
            low5_pairs["user"] == u
        ]

        print(
            f"\nUser {u} "
            f"(NP@10={low5.set_index('user').loc[u, 'NP@10_pct']:.1f}%, "
            f"cluster={int(labels[u])}):"
        )

        print(
            d[
                [
                    "user",
                    "item",
                    "actual",
                    "pred_global",
                    "pred_strict",
                    "err_global",
                    "err_strict"
                ]
            ].round(3).to_string(index=False)
        )

        print(
            f"  MAE global={d['err_global'].mean():.3f} "
            f"on {d['pred_global'].notna().sum()}/{len(d)} pairs; "
            f"MAE strict={d['err_strict'].mean():.3f} "
            f"on {d['pred_strict'].notna().sum()}/{len(d)} pairs"
        )

    # ========================================================
    # TASK 7: ASSOCIATION BETWEEN NP@10 AND PREDICTION ERROR
    # ========================================================

    title(
        "Task 7: Association between low neighbor preservation "
        "and prediction error"
    )

    valid_corr = per_user.dropna(
        subset=[
            "NP@10_fraction",
            "delta_MAE_common"
        ]
    )

    corr_pearson = (
        float(
            valid_corr["NP@10_fraction"].corr(
                valid_corr["delta_MAE_common"]
            )
        )
        if len(valid_corr) > 1
        else np.nan
    )

    corr_spearman = (
        float(
            valid_corr["NP@10_fraction"].corr(
                valid_corr["delta_MAE_common"],
                method="spearman"
            )
        )
        if len(valid_corr) > 1
        else np.nan
    )

    low_np_group = (
        valid_corr
        .sort_values("NP@10_fraction")
        .head(10)
    )

    high_np_group = (
        valid_corr
        .sort_values("NP@10_fraction")
        .tail(10)
    )

    print(
        f"Pearson correlation between NP@10 and "
        f"delta_MAE_common (strict - global): "
        f"{corr_pearson:.4f}"
    )

    print(
        f"Spearman correlation: {corr_spearman:.4f}"
    )

    print(
        f"Bottom-10 NP@10 users: "
        f"mean NP@10={low_np_group['NP@10_fraction'].mean():.3f}, "
        f"mean delta_MAE_common="
        f"{low_np_group['delta_MAE_common'].mean():.4f}"
    )

    print(
        f"Top-10 NP@10 users: "
        f"mean NP@10={high_np_group['NP@10_fraction'].mean():.3f}, "
        f"mean delta_MAE_common="
        f"{high_np_group['delta_MAE_common'].mean():.4f}"
    )

    task7 = per_user[
        [
            "user",
            "cluster",
            "NP@10_fraction",
            "NP@10_pct",
            "coverage_global_pct",
            "coverage_strict_pct",
            "MAE_global_common",
            "MAE_strict_common",
            "delta_MAE_common"
        ]
    ].copy()

    task7.to_csv(
        OUT / "task7_np10_vs_error.csv",
        index=False
    )

    # ========================================================
    # TASKS 8-9: BOUNDARY RELAXATION
    # ========================================================

    title(
        "Tasks 8-9: Boundary-relaxation strategy "
        "vs strict clustering vs global CF"
    )

    C_global = m * (m - 1) / 2.0

    cluster_sizes = np.array([
        (labels == c).sum()
        for c in np.unique(labels)
    ])

    C_cluster = float(
        sum(
            sz * (sz - 1) / 2.0
            for sz in cluster_sizes
        )
    )

    reduction_pct = (
        100.0 * (1.0 - C_cluster / C_global)
    )

    reduction_factor = (
        C_global / C_cluster
        if C_cluster > 0
        else np.inf
    )

    print(
        f"Global user pairs C_global = {C_global:,.0f}"
    )

    print(
        f"Within-cluster pairs C_cluster = {C_cluster:,.0f} "
        f"-> reduction = {reduction_pct:.2f}% "
        f"(factor {reduction_factor:.2f}x)"
    )

    # Offline cluster similarity time and memory

    t_cluster_sim, cluster_dense_entries, _ = (
        cluster_similarity_time_and_memory(
            R_full,
            labels,
            n_users
        )
    )

    print(
        f"Measured within-cluster similarity computation time: "
        f"{t_cluster_sim:.2f}s "
        f"(vs global {t_global_sim:.2f}s)"
    )

    mem_global_full = m * m * 8

    mem_global_tri = (
        m * (m - 1) / 2.0 * 8
    )

    mem_cluster_dense = (
        float(np.sum(cluster_sizes ** 2)) * 8
    )

    mem_cluster_blocks = C_cluster * 8

    print(
        f"Memory estimates (64-bit floats): "
        f"global dense {mem_global_full/1e6:.2f} MB "
        f"(triangular {mem_global_tri/1e6:.2f} MB); "
        f"cluster-restricted dense "
        f"{mem_cluster_dense/1e6:.2f} MB "
        f"(blocks {mem_cluster_blocks/1e6:.2f} MB)"
    )

    # Boundary relaxation

    B_VALUES = [5, 10, 20, 40]

    relaxed_summary = []

    cross_search_times = {}

    relaxed_allowed_masks_by_b = {}

    for b in B_VALUES:

        t0 = time.perf_counter()

        masks = {}

        for u in range(n_users):

            same_mask = (
                labels == labels[u]
            )

            same_mask[u] = False

            outside = ~(
                labels == labels[u]
            )

            top_out = top_neighbors(
                sim_disc[u],
                b,
                allowed=outside
            )

            mask = same_mask.copy()

            mask[top_out] = True

            masks[u] = mask

        cross_search_times[b] = (
            time.perf_counter() - t0
        )

        relaxed_allowed_masks_by_b[b] = masks

        print(
            f"b={b}: cross-cluster top-b search "
            f"for all {n_users} users took "
            f"{cross_search_times[b]:.2f}s"
        )

    for b in B_VALUES:

        model_rel = UserCF(
            R_full,
            sim_disc,
            centered=centered
        )

        t0 = time.perf_counter()

        res_rel = evaluate(
            data["test"],
            tu,
            model_rel,
            [global_k],
            allowed_fn=lambda u, masks=relaxed_allowed_masks_by_b[b]: masks[u]
        )

        t_pred = time.perf_counter() - t0

        res_rel = res_rel.rename(
            columns={
                f"pred_k{global_k}": "pred_relaxed"
            }
        )

        met = metrics(
            res_rel,
            "pred_relaxed"
        )

        # Compare relaxed with strict

        merged_rel = res_rel.merge(
            res_strict,
            on=["user", "item", "actual"],
            how="outer"
        )

        both = merged_rel.dropna(
            subset=[
                "pred_relaxed",
                "pred_strict"
            ]
        )

        err_rel = (
            both["pred_relaxed"]
            - both["actual"]
        ).abs()

        err_st = (
            both["pred_strict"]
            - both["actual"]
        ).abs()

        improved = int(
            (err_rel < err_st - 1e-12).sum()
        )

        worsened = int(
            (err_rel > err_st + 1e-12).sum()
        )

        same_err = int(
            (err_rel - err_st).abs().le(1e-12).sum()
        )

        relaxed_summary.append({

            "method": (
                f"Boundary-relaxed clustering (b={b})"
            ),

            "b": b,

            "MAE": met["MAE"],

            "RMSE": met["RMSE"],

            "coverage_pct": met["coverage"],

            "N": met["N"],

            "E": met["E"],

            "pred_time_s": t_pred,

            "cross_search_time_all_users_s": (
                cross_search_times[b]
            ),

            "improved_vs_strict": improved,

            "worsened_vs_strict": worsened,

            "same_error": same_err,

            "common_pairs": len(both),
        })

        print(
            f"b={b}: MAE={met['MAE']:.4f}, "
            f"RMSE={met['RMSE']:.4f}, "
            f"coverage={met['coverage']:.2f}% "
            f"({met['N']}/{met['E']}), "
            f"pred_time={t_pred:.3f}s; "
            f"vs strict: improved {improved}, "
            f"worsened {worsened}, same {same_err}"
        )

        # Save examples where relaxation worsened error

        both = both.copy()

        both["err_relaxed"] = err_rel.values

        both["err_strict"] = err_st.values

        both["delta_err"] = (
            both["err_relaxed"]
            - both["err_strict"]
        )

        worse_ex = (
            both
            .sort_values(
                "delta_err",
                ascending=False
            )
            .head(10)
        )

        worse_ex.to_csv(
            OUT / f"q3_7_relaxed_worse_examples_b{b}.csv",
            index=False
        )

    # --------------------------------------------------------
    # STRICT AND GLOBAL SUMMARY
    # --------------------------------------------------------

    strict_summary = {

        "method": "Strict clustering CF",

        "b": 0,

        "MAE": met_strict["MAE"],

        "RMSE": met_strict["RMSE"],

        "coverage_pct": met_strict["coverage"],

        "N": met_strict["N"],

        "E": met_strict["E"],

        "pred_time_s": t_strict_pred,

        "cross_search_time_all_users_s": 0.0,

        "improved_vs_strict": 0,

        "worsened_vs_strict": 0,

        "same_error": len(res_strict),

        "common_pairs": len(res_strict),
    }

    global_summary = {

        "method": "Global CF",

        "b": None,

        "MAE": met_global["MAE"],

        "RMSE": met_global["RMSE"],

        "coverage_pct": met_global["coverage"],

        "N": met_global["N"],

        "E": met_global["E"],

        "pred_time_s": t_global_pred,

        "cross_search_time_all_users_s": 0.0,

        "improved_vs_strict": None,

        "worsened_vs_strict": None,

        "same_error": None,

        "common_pairs": None,
    }

    # ========================================================
    # COMBINE ALL METHODS
    # ========================================================

    comparison_rows = [
        global_summary,
        strict_summary
    ] + relaxed_summary

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df.to_csv(
        OUT / "task8_9_method_comparison.csv",
        index=False
    )

    title(
        "Final Comparison: Global vs Strict "
        "vs Boundary-Relaxed CF"
    )

    print(
        comparison_df.round(4).to_string(index=False)
    )

    # ========================================================
    # TASK 10: PERFORMANCE AND EFFICIENCY ANALYSIS
    # ========================================================

    title(
        "Task 10: Performance and efficiency analysis"
    )

    # --------------------------------------------------------
    # MAE AND RMSE COMPARISON
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5)
    )

    axes[0].bar(
        comparison_df["method"],
        comparison_df["MAE"]
    )

    axes[0].set_title(
        "MAE Comparison"
    )

    axes[0].set_ylabel(
        "Mean Absolute Error"
    )

    axes[0].tick_params(
        axis="x",
        rotation=30
    )

    axes[1].bar(
        comparison_df["method"],
        comparison_df["RMSE"]
    )

    axes[1].set_title(
        "RMSE Comparison"
    )

    axes[1].set_ylabel(
        "Root Mean Squared Error"
    )

    axes[1].tick_params(
        axis="x",
        rotation=30
    )

    plt.tight_layout()

    plt.savefig(
        OUT / "task10_accuracy_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # COVERAGE COMPARISON
    # --------------------------------------------------------

    plt.figure(
        figsize=(11, 5)
    )

    plt.bar(
        comparison_df["method"],
        comparison_df["coverage_pct"]
    )

    plt.title(
        "Prediction Coverage Comparison"
    )

    plt.ylabel(
        "Coverage (%)"
    )

    plt.xlabel(
        "Collaborative Filtering Method"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        OUT / "task10_coverage_comparison.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------------------------
    # PREDICTION TIME COMPARISON
    # --------------------------------------------------------

    plt.figure(
        figsize=(11, 5)
    )

    plt.bar(
        comparison_df["method"],
        comparison_df["pred_time_s"]
    )

    plt.title(
        "Prediction Time Comparison"
    )

    plt.ylabel(
        "Time (seconds)"
    )

    plt.xlabel(
        "Collaborative Filtering Method"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        OUT / "task10_prediction_time.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # NEIGHBOR PRESERVATION VISUALIZATION
    # ========================================================

    title(
        "Neighbor Preservation Visualization"
    )

    plt.figure(
        figsize=(9, 5)
    )

    plt.plot(
        q38["K"],
        q38["avg_NP@10_pct"],
        marker="o",
        label="Discounted similarity"
    )

    plt.plot(
        q38["K"],
        q38["avg_NP@10_undisc_pct"],
        marker="s",
        label="Undiscounted similarity"
    )

    plt.xlabel(
        "Number of Clusters (K)"
    )

    plt.ylabel(
        "Average NP@10 (%)"
    )

    plt.title(
        "Effect of K on Neighbor Preservation"
    )

    plt.xticks(K_LIST)

    plt.grid(
        True,
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUT / "np10_by_K.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # SAVE FINAL SUMMARY
    # ========================================================

    total_time = (
        time.perf_counter() - t_start
    )

    final_summary = {

        "primary_K": int(primary_K),

        "silhouette_best_K": int(sil_best_K),

        "elbow_K": int(elbow_K),

        "global_configuration": {

            "method": global_method,

            "beta": global_beta_int,

            "k": global_k
        },

        "neighbor_preservation": {

            "average_NP10_pct": avg_np10_pct,

            "pooled_NP10_pct": pooled_np10_pct,

            "undiscounted_NP10_pct": avg_np10_undisc
        },

        "prediction_performance": {

            "global_MAE": float(
                met_global["MAE"]
            ),

            "global_RMSE": float(
                met_global["RMSE"]
            ),

            "global_coverage": float(
                met_global["coverage"]
            ),

            "strict_MAE": float(
                met_strict["MAE"]
            ),

            "strict_RMSE": float(
                met_strict["RMSE"]
            ),

            "strict_coverage": float(
                met_strict["coverage"]
            )
        },

        "computational_efficiency": {

            "global_similarity_time_s": float(
                t_global_sim
            ),

            "cluster_similarity_time_s": float(
                t_cluster_sim
            ),

            "global_prediction_time_s": float(
                t_global_pred
            ),

            "strict_prediction_time_s": float(
                t_strict_pred
            ),

            "pair_reduction_pct": float(
                reduction_pct
            ),

            "pair_reduction_factor": float(
                reduction_factor
            )
        },

        "correlations": {

            "pearson": (
                float(corr_pearson)
                if np.isfinite(corr_pearson)
                else None
            ),

            "spearman": (
                float(corr_spearman)
                if np.isfinite(corr_spearman)
                else None
            )
        },

        "total_execution_time_s": float(
            total_time
        )
    }

    with open(
        OUT / "final_summary.json",
        "w"
    ) as f:

        json.dump(
            final_summary,
            f,
            indent=4,
            allow_nan=True
        )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    title(
        "SECTION 3 PART 2 COMPLETED"
    )

    print(
        f"Primary K: {primary_K}"
    )

    print(
        f"Average NP@10: {avg_np10_pct:.2f}%"
    )

    print(
        f"Global MAE: {met_global['MAE']:.4f}"
    )

    print(
        f"Strict CF MAE: {met_strict['MAE']:.4f}"
    )

    print(
        f"Global coverage: "
        f"{met_global['coverage']:.2f}%"
    )

    print(
        f"Strict coverage: "
        f"{met_strict['coverage']:.2f}%"
    )

    print(
        f"Pair reduction: {reduction_pct:.2f}%"
    )

    print(
        f"Total execution time: {total_time:.2f} seconds"
    )

    print(
        "\nAll results saved in:"
    )

    print(OUT)

    print(
        "\nGenerated files:"
    )

    for file in sorted(OUT.iterdir()):

        if file.is_file():
            print(f"  - {file.name}")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
