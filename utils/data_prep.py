# Name: Peter Abdelmasih    Student ID: 223106175
# AIE425 - Assignment 1 (Track C)
# data_prep.py : clean the ratings, take a sample of users, split into train / validation / test
#                and pick the 30 target users.  Everything uses seed 425.

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 425
N_USERS = 3000            # users kept in the sample (see README for why we sample)
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "ratings.csv"
OUT = ROOT / "results" / "data"


def split_per_user(df, frac, rng):
    """Hold out `frac` of each user's ratings. Returns (kept, held_out).
    Held out ratings whose item is not in `kept` are moved back, so every
    held out item and user still appears in the kept part."""
    score = rng.random(len(df))
    d = df.assign(score=score)
    d["rank"] = d.groupby("user_id")["score"].rank(method="first")
    n_u = d.groupby("user_id")["user_id"].transform("size")
    held = d["rank"] <= np.round(frac * n_u)
    kept_df, held_df = d[~held], d[held]

    ok = held_df["book_id"].isin(set(kept_df["book_id"]))
    kept_df = pd.concat([kept_df, held_df[~ok]])
    held_df = held_df[ok]
    cols = ["user_id", "book_id", "rating"]
    return kept_df[cols], held_df[cols]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    stats = {}

    raw = pd.read_csv(DATA)
    stats["raw_rows"] = len(raw)

    # 1. cleaning: invalid ratings and duplicates
    raw = raw.dropna()
    bad = ~raw["rating"].between(1, 5)
    stats["invalid_removed"] = int(bad.sum())
    raw = raw[~bad]
    dup = raw.duplicated(["user_id", "book_id"], keep="last")
    stats["duplicates_removed"] = int(dup.sum())      # conflict rule: keep the last rating
    raw = raw[~dup]
    stats["clean_rows"] = len(raw)
    stats["clean_users"] = int(raw["user_id"].nunique())
    stats["clean_items"] = int(raw["book_id"].nunique())

    # 2. sample of users (all their ratings are kept)
    users = np.sort(raw["user_id"].unique())
    pick = rng.choice(users, size=N_USERS, replace=False)
    df = raw[raw["user_id"].isin(pick)].reset_index(drop=True)

    # re-index users and items to 0..n-1
    uid = {u: i for i, u in enumerate(np.sort(df["user_id"].unique()))}
    iid = {b: i for i, b in enumerate(np.sort(df["book_id"].unique()))}
    df["user_id"] = df["user_id"].map(uid)
    df["book_id"] = df["book_id"].map(iid)
    df["rating"] = df["rating"].astype(float)
    stats["sample_users"] = len(uid)
    stats["sample_items"] = len(iid)
    stats["sample_ratings"] = len(df)
    stats["sample_density_pct"] = 100 * len(df) / (len(uid) * len(iid))

    # 3. test set = 20% of the ratings
    train_full, test = split_per_user(df, 0.20, rng)
    # 4. validation = 20% of what is left
    train_sub, val = split_per_user(train_full, 0.20, rng)
    stats["train_full"], stats["train_sub"] = len(train_full), len(train_sub)
    stats["validation"], stats["test"] = len(val), len(test)

    # 5. target users: >= 20 training ratings and >= 10 test ratings,
    #    10 from each activity level (low / medium / high = terciles of #train ratings)
    n_train = train_full.groupby("user_id").size()
    n_test = test.groupby("user_id").size()
    ok = n_train[(n_train >= 20) & (n_test.reindex(n_train.index).fillna(0) >= 10)]
    q1, q2 = ok.quantile([1 / 3, 2 / 3])
    groups = {"low": ok[ok <= q1], "medium": ok[(ok > q1) & (ok <= q2)], "high": ok[ok > q2]}
    rows = []
    for name, g in groups.items():
        chosen = rng.choice(g.index.values, size=10, replace=False)
        rows += [(int(u), name, int(n_train[u]), int(n_test[u])) for u in chosen]
    targets = pd.DataFrame(rows, columns=["user", "activity", "n_train", "n_test"])
    stats["eligible_target_users"] = int(len(ok))
    stats["activity_cutoffs"] = [float(q1), float(q2)]

    for name, d in [("train_full", train_full), ("train_sub", train_sub), ("val", val), ("test", test)]:
        d.to_csv(OUT / f"{name}.csv", index=False)
    targets.to_csv(OUT / "target_users.csv", index=False)
    with open(OUT / "data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    print(targets.groupby("activity")[["n_train", "n_test"]].mean())


def load():
    """Load the saved splits (used by the other scripts)."""
    d = {n: pd.read_csv(OUT / f"{n}.csv") for n in ["train_full", "train_sub", "val", "test"]}
    d["targets"] = pd.read_csv(OUT / "target_users.csv")
    n_users = int(max(x["user_id"].max() for x in [d["train_full"], d["test"]]) + 1)
    n_items = int(max(x["book_id"].max() for x in [d["train_full"], d["test"]]) + 1)
    return d, n_users, n_items


if __name__ == "__main__":
    main()
