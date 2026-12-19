import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.cf_engine import CFEngine, SimCache, discount, load_split
from utils.config import (BETAS, CASE2_DIR, METHODS, METHOD_COLORS, METHOD_LABELS, MIN_CO,
                          beta_label, save_csv, save_json)
from utils.metrics import compare, evaluate

K = 10
MEANINGFUL_RANGE = (0.05, 0.95)   # share of eligible pairs a beta must affect
COVERAGE_SLACK = 0.02             # 2 percentage points
VARIANT_THRESHOLDS = [0.1, 0.3]   # supplementary: minimum discounted similarity
PERCENTILES = [10, 25, 50, 75, 90, 95, 99]


def overlap_distribution(cache, targets):
    n = np.concatenate([np.delete(cache.get(u - 1)[1], u - 1) for u in targets])
    rows = []
    for label, values in [("all pairs with n_co>=1", n[n >= 1]),
                          (f"eligible pairs n_co>={MIN_CO}", n[n >= MIN_CO])]:
        row = {"population": label, "n_pairs": len(values), "mean": values.mean(),
               "max": int(values.max())}
        row.update({f"p{p}": float(np.percentile(values, p)) for p in PERCENTILES})
        rows.append(row)
    eligible = n[n >= MIN_CO]
    check = []
    for beta in BETAS:
        share = float((eligible < beta).mean())
        check.append({"beta": beta, "share_eligible_pairs_with_n_co_below_beta": share,
                      "meaningful": MEANINGFUL_RANGE[0] <= share <= MEANINGFUL_RANGE[1]})
    return pd.DataFrame(rows), pd.DataFrame(check)


def neighbor_sets(engine, cache, targets, beta):
    out = {}
    for u in targets:
        sim_row, n_row = cache.get(u - 1)
        ids, _, n_co = engine.top_neighbors(sim_row, n_row, K, beta)
        out[u] = (set(ids.tolist()), n_co)
    return out


def coverage_with_threshold(engine, cache, pairs, beta, tau):
    """Variant only: a pair is covered if some rater of the item has DS > tau."""
    covered = 0
    for user_id, item_id in zip(pairs["user_id"], pairs["item_id"]):
        sim_row, n_row = cache.get(user_id - 1)
        raters = engine.item_raters(item_id - 1)[0]
        covered += any(round(discount(float(sim_row[v]), int(n_row[v]), beta), 10) > tau for v in raters)
    return covered / len(pairs)


def negative_study(engine, caches, targets, betas):
    rows, counts = [], []
    for method in METHODS:
        sims = np.concatenate([caches[method].get(u - 1)[0] for u in targets])
        n = np.concatenate([caches[method].get(u - 1)[1] for u in targets])
        defined = ~np.isnan(sims)
        counts.append({"method": method, "defined": int(defined.sum()),
                       "negative": int((np.round(sims[defined], 10) < 0).sum()),
                       "share_negative": float((np.round(sims[defined], 10) < 0).mean()),
                       "zero": int((np.round(sims[defined], 10) == 0).sum()),
                       "undefined_with_n_co_ge2": int((np.isnan(sims) & (n >= MIN_CO)).sum())})
        # Examples: for the first targets, a strong low-overlap and a high-overlap negative pair
        u = targets[0]
        sim_row, n_row = caches[method].get(u - 1)
        with np.errstate(invalid="ignore"):
            neg = np.flatnonzero(sim_row < -0.001)
        if len(neg) == 0:
            continue
        low = neg[np.lexsort((neg, np.round(sim_row[neg], 10), n_row[neg]))][:1]
        high = neg[np.lexsort((neg, -n_row[neg]))][:1]
        for v in np.concatenate([low, high]):
            row = {"method": method, "user_id": u, "neighbor_id": v + 1,
                   "n_co": int(n_row[v]), "similarity": sim_row[v]}
            for beta in betas:
                row[f"ds_beta{beta}"] = float(discount(sim_row[v], n_row[v], beta))
            rows.append(row)
    return pd.DataFrame(counts), pd.DataFrame(rows)


def reorder_example(engine, caches, targets, beta):
    """Q2.7: neighbor A with lower original similarity than B but higher DS."""
    rows = []
    for method in METHODS:
        for u in targets:
            sim_row, n_row = caches[method].get(u - 1)
            b_ids = engine.top_neighbors(sim_row, n_row, K)[0]                    # original top
            a_ids = engine.top_neighbors(sim_row, n_row, K, beta[method])[0]      # discounted top
            if len(a_ids) == 0 or len(b_ids) == 0:
                continue
            a, b = a_ids[0], b_ids[0]
            ds_a = float(discount(sim_row[a], n_row[a], beta[method]))
            ds_b = float(discount(sim_row[b], n_row[b], beta[method]))
            if sim_row[a] < sim_row[b] and ds_a > ds_b:
                rows.append({"method": method, "beta": beta[method], "user_id": u,
                             "A_id": a + 1, "A_sim": sim_row[a], "A_n_co": int(n_row[a]), "A_ds": ds_a,
                             "B_id": b + 1, "B_sim": sim_row[b], "B_n_co": int(n_row[b]), "B_ds": ds_b})
                break
    return pd.DataFrame(rows)


def make_plots(table, betas):
    labels = [beta_label(b) for b in [None] + betas]
    x = np.arange(len(labels))
    for metric, ylabel, fname in [("mae", "MAE", "mae_vs_beta.png"),
                                  ("coverage", "Coverage (%)", "coverage_vs_beta.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, split, title in [(axes[0], "val", "Validation"), (axes[1], "test", "Test (E)")]:
            for method, style in zip(METHODS, ["o-", "s--", "^:"]):
                part = table[table["method"] == method].set_index("beta").loc[labels]
                y = part[f"{split}_{metric}"] * (100 if metric == "coverage" else 1)
                ax.plot(x, y, style, color=METHOD_COLORS[method], label=METHOD_LABELS[method])
            ax.set_title(f"{title}: {ylabel} vs discount threshold (k={K})")
            ax.set_xticks(x, labels)
            ax.set_xlabel("Discount threshold beta")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(CASE2_DIR / fname, dpi=200)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.26
    bx = np.arange(len(betas))
    for j, method in enumerate(METHODS):
        part = table[table["method"] == method].set_index("beta").loc[[beta_label(b) for b in betas]]
        ax.bar(bx + (j - 1) * width, part["pct_neighbors_replaced"], width,
               color=METHOD_COLORS[method], label=METHOD_LABELS[method])
    ax.set_title("Top-10 neighbors replaced by discounting (30 target users)")
    ax.set_xticks(bx, [str(b) for b in betas])
    ax.set_xlabel("Discount threshold beta")
    ax.set_ylabel("Neighbors replaced (%)")
    ax.set_ylim(0, 122)
    ax.legend(loc="upper center", ncol=3)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(CASE2_DIR / "neighbor_replacement.png", dpi=200)
    plt.close(fig)


def main():
    CASE2_DIR.mkdir(parents=True, exist_ok=True)
    targets = load_split("target_users")["user_id"].tolist()
    pairs = load_split("target_test_pairs")
    extended = load_split("extended_test_pairs")
    val_pairs = load_split("val_eval_pairs")
    val_users = load_split("validation_users")["user_id"].tolist()
    engine = CFEngine(load_split("train"))
    engine_sub = CFEngine(load_split("train_sub"))

    caches = {m: SimCache(engine, targets, m) for m in METHODS}
    percentiles, check = overlap_distribution(caches["raw_cosine"], targets)
    save_csv(percentiles, CASE2_DIR / "overlap_percentiles.csv")
    save_csv(check, CASE2_DIR / "beta_meaningfulness.csv")
    betas = [int(b) for b in check[check["meaningful"]]["beta"]]
    print(percentiles.round(2).to_string(index=False))
    print(check.to_string(index=False))

    rows, val_best_preds, test_preds, ext_preds, thresholds = [], {}, {}, {}, []
    for method in METHODS:
        cache_val = SimCache(engine_sub, val_users, method)
        cache_ext = SimCache(engine, extended["user_id"], method)
        base_sets = neighbor_sets(engine, caches[method], targets, None)
        for beta in [None] + betas:
            sets = neighbor_sets(engine, caches[method], targets, beta)
            replaced = [100 * len(base_sets[u][0] - sets[u][0]) / len(base_sets[u][0])
                        for u in targets if base_sets[u][0]]
            test_preds[(method, beta)] = caches[method].predict(pairs, K, beta)
            ext_preds[(method, beta)] = cache_ext.predict(extended, K, beta)
            val_preds = cache_val.predict(val_pairs, K, beta)
            val_best_preds[(method, beta)] = val_preds
            row = {"method": method, "beta": beta_label(beta),
                   "pct_neighbors_replaced": float(np.mean(replaced)),
                   "mean_n_co_of_top10": float(np.concatenate([sets[u][1] for u in targets]).mean())}
            for split, frame in [("val", val_preds), ("test", test_preds[(method, beta)]),
                                 ("extended", ext_preds[(method, beta)])]:
                res = evaluate(frame)
                for key in ("mae", "rmse", "coverage", "n_predicted", "n_requested"):
                    row[f"{split}_{key}"] = res[key]
            row["test_mean_n_used"] = float(test_preds[(method, beta)]["n_used"].mean())
            rows.append(row)
            for tau in VARIANT_THRESHOLDS:
                thresholds.append({"method": method, "beta": beta_label(beta), "tau": tau,
                                   "val_coverage": coverage_with_threshold(engine_sub, cache_val,
                                                                           val_pairs, beta, tau)})
            print(method, beta, {k: round(v, 4) for k, v in row.items()
                                 if isinstance(v, float)})
    table = pd.DataFrame(rows)

    # Selection on validation only
    best, selection = {}, []
    for method in METHODS:
        part = table[table["method"] == method].copy()
        base_cov = float(part[part["beta"] == "none"]["val_coverage"].iloc[0])
        ok = part[part["val_coverage"] >= base_cov - COVERAGE_SLACK]
        winner = ok.sort_values("val_mae", kind="mergesort").iloc[0]
        best[method] = None if winner["beta"] == "none" else int(winner["beta"])
        selection.append({"method": method, "best_beta": winner["beta"], "val_mae": winner["val_mae"],
                          "val_coverage": winner["val_coverage"],
                          "no_discount_val_coverage": base_cov, "n_admissible": len(ok)})
    selection = pd.DataFrame(selection)
    table["selected"] = [row["beta"] == beta_label(best[row["method"]]) for _, row in table.iterrows()]
    save_csv(table, CASE2_DIR / "metrics_by_beta.csv")
    save_csv(selection, CASE2_DIR / "selected_beta.csv")
    save_json({m: best[m] for m in METHODS}, CASE2_DIR / "selected_beta.json")
    save_csv(pd.DataFrame(thresholds), CASE2_DIR / "variant_threshold_coverage.csv")

    # Common-subset comparison across beta values of each method (test E)
    commons = []
    for method in METHODS:
        res = compare({beta_label(b): test_preds[(method, b)] for b in [None] + betas})
        res = res.rename(columns={"method": "beta"})
        res.insert(0, "method", method)
        commons.append(res)
    save_csv(pd.concat(commons), CASE2_DIR / "test_common_subset_by_beta.csv")
    # Same comparison across the three measures at their selected beta
    save_csv(compare({m: test_preds[(m, best[m])] for m in METHODS}),
             CASE2_DIR / "test_selected_beta_across_methods.csv")

    # Pairs improved / worsened by discounting (no discount vs selected beta)
    changes, counts = [], []
    for method in METHODS:
        beta = best[method] if best[method] is not None else 20
        a, b = test_preds[(method, None)], test_preds[(method, beta)]
        both = a["pred"].notna() & b["pred"].notna()
        frame = a[both][["user_id", "item_id", "rating"]].copy()
        frame["pred_none"] = a[both]["pred"]
        frame["pred_discounted"] = b[both]["pred"]
        frame["err_none"] = (frame["pred_none"] - frame["rating"]).abs()
        frame["err_discounted"] = (frame["pred_discounted"] - frame["rating"]).abs()
        frame["improvement"] = frame["err_none"] - frame["err_discounted"]
        frame.insert(0, "beta", beta)
        frame.insert(0, "method", method)
        counts.append({"method": method, "beta": beta, "pairs": len(frame),
                       "improved": int((frame["improvement"] > 1e-9).sum()),
                       "worsened": int((frame["improvement"] < -1e-9).sum()),
                       "unchanged": int((frame["improvement"].abs() <= 1e-9).sum())})
        ordered = frame.sort_values("improvement", ascending=False, kind="mergesort")
        top = ordered[ordered["improvement"] > 0].head(2).assign(effect="improved")
        bottom = ordered[ordered["improvement"] < 0].tail(2).assign(effect="worsened")
        changes += [top, bottom]
    changes = pd.concat(changes)
    save_csv(changes, CASE2_DIR / "improved_and_worsened_pairs.csv")
    save_csv(pd.DataFrame(counts), CASE2_DIR / "improved_worsened_counts.csv")

    neg_counts, neg_examples = negative_study(engine, caches, targets, betas)
    save_csv(neg_counts, CASE2_DIR / "negative_similarity_counts.csv")
    save_csv(neg_examples, CASE2_DIR / "negative_similarity_examples.csv")

    example_beta = {m: best[m] if best[m] is not None else 20 for m in METHODS}
    reorder = reorder_example(engine, caches, targets, example_beta)
    save_csv(reorder, CASE2_DIR / "q27_reorder_examples.csv")
    # Small constructed example for Q2.7
    beta = 20
    constructed = {"beta": beta, "A_sim": 0.6, "A_n_co": 30, "B_sim": 0.9, "B_n_co": 4}
    constructed["A_ds"] = float(discount(0.6, 30, beta))
    constructed["B_ds"] = float(discount(0.9, 4, beta))
    negative = {"sim": -0.8, "n_co": 5, "beta": beta, "ds": float(discount(-0.8, 5, beta))}
    save_json({"q27_constructed": constructed, "q24_constructed": negative,
               "betas_tested": betas, "betas_removed": [b for b in BETAS if b not in betas],
               "meaningful_rule": list(MEANINGFUL_RANGE), "coverage_slack": COVERAGE_SLACK,
               "variant_thresholds": VARIANT_THRESHOLDS}, CASE2_DIR / "case2_answers.json")
    make_plots(table, betas)
    print(selection.to_string(index=False))
    print(pd.DataFrame(counts).to_string(index=False))
    print(changes.round(3).to_string(index=False))
    print(neg_counts.round(3).to_string(index=False))
    print(neg_examples.round(3).to_string(index=False))
    print(reorder.round(3).to_string(index=False))
    print(pd.DataFrame(thresholds).pivot_table(index=["method", "tau"], columns="beta",
                                               values="val_coverage").round(4))


if __name__ == "__main__":
    main()