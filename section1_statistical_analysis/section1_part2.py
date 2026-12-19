"""
AIE425 Intelligent Recommender Systems - Assignment 1
Track B: Section 1 Part 2 - Co-Rating Evidence and Similarity Reliability

Inputs:
  --train    results/data/train_full.csv   columns: user_id, book_id, rating
  --test     results/data/test.csv         columns: user_id, book_id, rating
  --targets  results/data/target_users.csv columns: user, activity, n_train, n_test

Outputs (under --out, default results/track_b):
  eligible_test_pairs.csv
  eligible_test_summary_by_target.csv
  target_candidate_coratings.csv.gz
  corating_summary_by_target.csv
  low_overlap_high_cosine_pairs.csv
  large_overlap_pairs.csv
  high_agreement_low_overlap_pairs.csv
  cosine_vs_corated_scatter.png
  track_b_part2_summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEED = 425


def normalize_ratings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {}
    for c in df.columns:
        if c in {"user", "userid", "user_id"}:
            rename[c] = "user_id"
        elif c in {"book", "bookid", "book_id", "item", "item_id", "itemid"}:
            rename[c] = "book_id"
        elif c in {"rating", "ratings", "score"}:
            rename[c] = "rating"
    df = df.rename(columns=rename)
    missing = {"user_id", "book_id", "rating"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required rating columns: {missing}")
    df = df[["user_id", "book_id", "rating"]].copy()
    df["user_id"] = df["user_id"].astype(int)
    df["book_id"] = df["book_id"].astype(int)
    df["rating"] = df["rating"].astype(float)
    df = df.dropna()
    df = df[(df.rating >= 1.0) & (df.rating <= 5.0)]
    df = df.drop_duplicates()
    df = df.groupby(["user_id", "book_id"], as_index=False)["rating"].mean()
    return df


def normalize_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    rename = {}
    for c in df.columns:
        if c in {"user", "user_id", "userid"}:
            rename[c] = "user_id"
        elif c in {"activity", "activity_stratum", "stratum"}:
            rename[c] = "activity_stratum"
        elif c in {"n_train", "train_ratings"}:
            rename[c] = "train_ratings"
        elif c in {"n_test", "test_ratings"}:
            rename[c] = "test_ratings"
    df = df.rename(columns=rename)
    if "user_id" not in df.columns:
        raise ValueError("target_users.csv must contain a user/user_id column.")
    keep = [c for c in ["user_id", "activity_stratum", "train_ratings", "test_ratings"]
            if c in df.columns]
    df = df[keep].copy()
    df["user_id"] = df["user_id"].astype(int)
    return df


def build_user_item_matrix(train: pd.DataFrame):
    users = np.sort(train["user_id"].unique())
    items = np.sort(train["book_id"].unique())
    u_index = {u: i for i, u in enumerate(users)}
    i_index = {b: i for i, b in enumerate(items)}
    rows = train["user_id"].map(u_index).to_numpy()
    cols = train["book_id"].map(i_index).to_numpy()
    data = train["rating"].to_numpy(dtype=float)
    X = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
    B = X.copy()
    B.data = np.ones_like(B.data, dtype=float)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    n_ratings = np.asarray(B.sum(axis=1)).ravel().astype(int)
    return X, B, users, items, u_index, norms, n_ratings


def user_rating_maps(train: pd.DataFrame, needed_users):
    sub = train[train["user_id"].isin(needed_users)]
    return {
        int(u): dict(zip(g["book_id"].astype(int), g["rating"].astype(float)))
        for u, g in sub.groupby("user_id")
    }


def add_agreement(pairs: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        out = pairs.copy()
        out["mean_abs_diff"] = pd.Series(dtype=float)
        out["high_agreement"] = pd.Series(dtype=bool)
        return out

    needed = set(pairs["target_user"].astype(int)) | set(pairs["candidate_user"].astype(int))
    maps = user_rating_maps(train, needed)

    mad = []
    for _, row in pairs.iterrows():
        u = int(row["target_user"])
        v = int(row["candidate_user"])
        a = maps.get(u, {})
        b = maps.get(v, {})
        common = set(a) & set(b)
        if common:
            mad.append(float(np.mean([abs(a[i] - b[i]) for i in common])))
        else:
            mad.append(np.nan)

    out = pairs.copy()
    out["mean_abs_diff"] = mad
    out["high_agreement"] = out["mean_abs_diff"] <= 0.5
    return out


def select_low_overlap_high_cosine(all_pairs: pd.DataFrame, top_n: int = 20):
    for max_co in [3, 5, 10]:
        sub = all_pairs[all_pairs["co_count"] <= max_co]
        if len(sub) >= 5:
            out = sub.sort_values(
                ["cosine", "co_count"], ascending=[False, True]
            ).head(top_n).copy()
            out["low_overlap_max_co"] = max_co
            return out, max_co
    raise RuntimeError("Could not find at least 5 low-overlap pairs.")


def select_large_overlap(all_pairs: pd.DataFrame, top_n: int = 20):
    for min_co in [10, 8, 5, 3]:
        sub = all_pairs[all_pairs["co_count"] >= min_co]
        if len(sub) >= 5:
            out = sub.sort_values(
                ["co_count", "cosine"], ascending=[False, False]
            ).head(top_n).copy()
            out["large_overlap_min_co"] = min_co
            return out, min_co
    raise RuntimeError("Could not find at least 5 large-overlap pairs.")


def find_high_agreement_low_overlap(all_pairs: pd.DataFrame, train: pd.DataFrame):
    for max_co, relative_cap, n_scan in [
        (3, 0.10, 500),
        (3, 0.20, 2000),
        (5, 0.20, 5000),
    ]:
        sub = (
            all_pairs[all_pairs["co_count"] <= max_co]
            .sort_values("cosine", ascending=False)
            .head(n_scan)
            .copy()
        )
        sub = add_agreement(sub, train)
        sub["low_relative_overlap"] = sub["overlap_ratio"] <= relative_cap
        out = sub[
            (sub["high_agreement"]) & (sub["low_relative_overlap"])
        ].sort_values(["cosine", "co_count"], ascending=[False, True]).head(10)
        if len(out) >= 5:
            out["selection_max_co"] = max_co
            out["relative_overlap_cap"] = relative_cap
            return out
    return pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train",   default=r"results\data\train_full.csv")
    ap.add_argument("--test",    default=r"results\data\test.csv")
    ap.add_argument("--targets", default=r"results\data\target_users.csv")
    ap.add_argument("--out",     default=r"results\track_b")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = normalize_ratings(pd.read_csv(args.train))
    test = normalize_ratings(pd.read_csv(args.test))
    targets = normalize_targets(pd.read_csv(args.targets))

    # sanity: n_train in target_users must match train_full counts
    counts = train.groupby("user_id").size()
    if "train_ratings" in targets.columns:
        targets = targets.copy()
        targets["actual_train_count"] = targets["user_id"].map(counts).fillna(0).astype(int)
        mism = targets[targets["train_ratings"] != targets["actual_train_count"]]
        if len(mism):
            print(f"[WARN] {len(mism)} target users have n_train != train_full count:")
            print(mism[["user_id", "train_ratings", "actual_train_count"]].to_string(index=False))

    X, B, users, items, u_index, norms, n_ratings = build_user_item_matrix(train)

    # ---------- eligible test pairs E ----------
    train_items = set(train["book_id"].unique())
    E = test[test["user_id"].isin(targets["user_id"])].copy()
    E["item_in_train"] = E["book_id"].isin(train_items)
    if "activity_stratum" in targets.columns:
        E = E.merge(targets[["user_id", "activity_stratum"]], on="user_id", how="left")
    E = E.sort_values(["user_id", "book_id"]).reset_index(drop=True)
    E.to_csv(out_dir / "eligible_test_pairs.csv", index=False)

    elig_summary = (
        E.groupby("user_id")
        .agg(
            n_test_pairs=("book_id", "count"),
            n_eligible_item_in_train=("item_in_train", "sum"),
        )
        .reset_index()
    )
    elig_summary.to_csv(out_dir / "eligible_test_summary_by_target.csv", index=False)

    # ---------- co-rating analysis ----------
    all_pairs = []
    for target_user in targets["user_id"].astype(int):
        if target_user not in u_index:
            print(f"[WARN] target user {target_user} not in train_full; skipped.")
            continue

        ui = u_index[target_user]
        xu_dense = X.getrow(ui).toarray().ravel()
        bu_dense = B.getrow(ui).toarray().ravel()

        dot = np.asarray(X.dot(xu_dense)).ravel()
        co = np.asarray(B.dot(bu_dense)).ravel()

        n_u = int(n_ratings[ui])
        n_v = n_ratings.astype(float)

        union = n_u + n_v - co
        jacc = np.divide(
            co, union,
            out=np.zeros_like(co, dtype=float),
            where=union > 0,
        )

        denom = norms[ui] * norms
        cos = np.divide(
            dot, denom,
            out=np.zeros_like(dot, dtype=float),
            where=(denom > 0),
        )

        mask = (co > 0) & (np.arange(len(users)) != ui)

        df = pd.DataFrame({
            "target_user": target_user,
            "candidate_user": users[mask],
            "co_count": co[mask].astype(int),
            "cosine": cos[mask],
            "jaccard": jacc[mask],
            "n_target": n_u,
            "n_candidate": n_v[mask].astype(int),
            "overlap_ratio": co[mask] / np.minimum(n_u, n_v[mask]),
        })
        all_pairs.append(df)

    if not all_pairs:
        raise RuntimeError("No target-candidate pairs computed. Check IDs and train file.")

    all_pairs = pd.concat(all_pairs, ignore_index=True)
    all_pairs.to_csv(
        out_dir / "target_candidate_coratings.csv.gz",
        index=False,
        compression="gzip",
    )

    summary_by_target = (
        all_pairs.groupby("target_user")
        .agg(
            n_candidates=("candidate_user", "count"),
            max_co_count=("co_count", "max"),
            median_co_count=("co_count", "median"),
            mean_cosine=("cosine", "mean"),
            max_cosine=("cosine", "max"),
            mean_jaccard=("jaccard", "mean"),
            max_jaccard=("jaccard", "max"),
        )
        .reset_index()
    )
    summary_by_target.to_csv(out_dir / "corating_summary_by_target.csv", index=False)

    low_high, low_threshold = select_low_overlap_high_cosine(all_pairs)
    low_high = add_agreement(low_high, train)
    low_high.to_csv(out_dir / "low_overlap_high_cosine_pairs.csv", index=False)

    large, large_threshold = select_large_overlap(all_pairs)
    large = add_agreement(large, train)
    large.to_csv(out_dir / "large_overlap_pairs.csv", index=False)

    high_agree_low_overlap = find_high_agreement_low_overlap(all_pairs, train)
    high_agree_low_overlap.to_csv(
        out_dir / "high_agreement_low_overlap_pairs.csv", index=False
    )

    # ---------- scatter plot ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    low = all_pairs[all_pairs["co_count"] < large_threshold]
    high = all_pairs[all_pairs["co_count"] >= large_threshold]

    ax.scatter(low["co_count"], low["cosine"], s=2, alpha=0.15,
               label=f"co < {large_threshold}")
    ax.scatter(high["co_count"], high["cosine"], s=4, alpha=0.30,
               label=f"co >= {large_threshold}")
    ax.set_xlabel("Number of co-rated items")
    ax.set_ylabel("Raw cosine similarity")
    ax.set_title("Raw cosine similarity vs co-rating overlap (target users, train_full)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cosine_vs_corated_scatter.png", dpi=300)
    plt.close(fig)

    # ---------- summary JSON ----------
    corr = float(all_pairs[["cosine", "jaccard"]].corr().iloc[0, 1])
    summary = {
        "seed": args.seed,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_target_users": int(targets["user_id"].nunique()),
        "n_target_candidate_pairs_with_co_gt_0": int(len(all_pairs)),
        "low_overlap_max_co_used": int(low_threshold),
        "large_overlap_min_co_used": int(large_threshold),
        "corr_cosine_jaccard": corr,
        "n_cosine_ge_0.95": int((all_pairs["cosine"] >= 0.95).sum()),
        "n_jaccard_ge_0.5": int((all_pairs["jaccard"] >= 0.5).sum()),
        "n_both_cosine_ge_0.95_and_jaccard_ge_0.5": int(
            ((all_pairs["cosine"] >= 0.95) & (all_pairs["jaccard"] >= 0.5)).sum()
        ),
        "n_low_overlap_high_cosine_returned": int(len(low_high)),
        "n_large_overlap_returned": int(len(large)),
        "n_high_agreement_low_overlap_returned": int(len(high_agree_low_overlap)),
        "n_eligible_test_pairs_E": int(len(E)),
        "n_E_items_present_in_train": int(E["item_in_train"].sum()),
        "n_E_items_absent_from_train": int((~E["item_in_train"]).sum()),
    }
    (out_dir / "track_b_part2_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print("\nTop 5 low-overlap / high-cosine pairs:")
    print(low_high[["target_user", "candidate_user", "co_count", "cosine",
                    "jaccard", "n_target", "n_candidate", "mean_abs_diff"]]
          .head().to_string(index=False))
    print("\nTop 5 large-overlap pairs:")
    print(large[["target_user", "candidate_user", "co_count", "cosine",
                 "jaccard", "n_target", "n_candidate", "mean_abs_diff"]]
          .head().to_string(index=False))
    print("\nWrote outputs to:", out_dir)


if __name__ == "__main__":
    main()