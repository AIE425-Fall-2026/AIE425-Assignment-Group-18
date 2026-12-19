## Name: Hassan Mohamed ID: 223101187


import csv
import sys
import time
import random
from pathlib import Path

import math
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = None
for candidate in (SCRIPT_DIR, *SCRIPT_DIR.parents):
    if (candidate / "utils").is_dir() and (candidate / "dataset").is_dir():
        ROOT = candidate
        break

if ROOT is None:
    raise FileNotFoundError(
        "Could not find the project root. The root folder must contain both "
        "'utils' and 'dataset' folders."
    )


sys.path.insert(0, str(ROOT / "utils"))
import data_prep
import cf_utils

OUT = ROOT / "results" / "section3_part3"
LABELS_DIR = ROOT / "results" / "section3_kmeans"      
TARGET_FILE = ROOT / "results" / "data" / "target_users.csv"    # made by utils/data_prep.py (first column = user)
FIT_TIMES_FILE = LABELS_DIR / "kmeans_fit_times.csv"   

SEED = 425
K_VALUES = [5, 10, 15, 20, 30, 50]
BETA = 20              
K_NEIGHBORS = 20       
MIN_CO = cf_utils.MIN_CO   # pairs with fewer co-rated items are undefined and are NOT used
MAX_OUTSIDE = 3        
OUTSIDE_MIN_SIM = 0.3  
REPEATS = 2            
N_TARGETS = 30
BYTES = 8              

OUT.mkdir(parents=True, exist_ok=True)

splits, n_users_total, n_items_total = data_prep.load()     # needs utils/data_prep.py run first
train = splits["train_full"]          # the 80% training part (same one the clustering used)
test = splits["test"]

train_users = train["user_id"].tolist()
train_books = train["book_id"].tolist()
train_ratings = train["rating"].tolist()
test_users = test["user_id"].tolist()
test_books = test["book_id"].tolist()
test_ratings = test["rating"].tolist()


user_count, user_total, user_square = {}, {}, {}
book_set = set()
for i in range(len(train_users)):
    user, book, rating = train_users[i], train_books[i], train_ratings[i]
    if user not in user_count:
        user_count[user] = 0
        user_total[user] = 0
        user_square[user] = 0
    user_count[user] += 1
    user_total[user] += rating
    user_square[user] += rating * rating
    book_set.add(book)

all_users = sorted(user_count)
m = len(all_users)
n_books = len(book_set)
user_mean = {}
for user in all_users:
    user_mean[user] = user_total[user] / user_count[user]

print("Users:", m)
print("Books:", n_books)
print("Training ratings:", len(train_users))


test_count = {}
for i in range(len(test_users)):
    if test_books[i] in book_set:
        user = test_users[i]
        if user not in test_count:
            test_count[user] = 0
        test_count[user] += 1

targets = []
if TARGET_FILE.exists():
    with open(TARGET_FILE, newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            targets.append(int(row[0]))
    targets.sort()
    print("Target users loaded from file:", len(targets))
else:
    
    eligible = []
    for user in all_users:
        if user_count[user] >= 20 and test_count.get(user, 0) >= 10:
            eligible.append((user_count[user], user))
    eligible.sort()
    if len(eligible) < N_TARGETS:
        raise ValueError(
            f"Only {len(eligible)} users meet the target-user requirements; "
            f"at least {N_TARGETS} are needed. Provide results/target_users.csv "
            "with the agreed target users, or adjust the eligibility rules."
        )
    third = len(eligible) // 3
    groups = [eligible[:third], eligible[third:2 * third], eligible[2 * third:]]
    rng = random.Random(SEED)
    for group in groups:
        if len(group) < N_TARGETS // 3:
            raise ValueError("Not enough eligible users in one activity group.")
        for pair in rng.sample(group, N_TARGETS // 3):
            targets.append(pair[1])
    targets.sort()
    with open(OUT / "target_users_used.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["user_id", "train_ratings", "eligible_test_ratings"])
        for user in targets:
            writer.writerow([user, user_count[user], test_count[user]])
    print("Target users selected (fallback, seed 425):", len(targets))

if not targets:
    raise ValueError("No target users were selected or loaded.")
if len(targets) != len(set(targets)):
    raise ValueError("The target-user file contains duplicate user IDs.")
unknown_targets = [user for user in targets if user not in user_count]
if unknown_targets:
    raise ValueError(
        "Some target users do not exist in the training split: "
        + str(unknown_targets[:10])
    )

target_set = set(targets)
target_pairs = {}                       
for user in targets:
    target_pairs[user] = []
for i in range(len(test_users)):
    if test_users[i] in target_set and test_books[i] in book_set:
        target_pairs[test_users[i]].append((test_books[i], test_ratings[i]))
n_pairs = 0
for user in targets:
    n_pairs += len(target_pairs[user])
print("Eligible test pairs for the target users:", n_pairs)



t0 = time.perf_counter()
raters = {}
target_centered = {}
for user in targets:
    target_centered[user] = {}
for i in range(len(train_users)):
    user, book = train_users[i], train_books[i]
    centered = train_ratings[i] - user_mean[user]
    if book not in raters:
        raters[book] = []
    raters[book].append((user, centered))
    if user in target_set:
        target_centered[user][book] = centered
time_index = time.perf_counter() - t0
print("Inverted index built in", round(time_index, 2), "seconds")



t0 = time.perf_counter()
raw_features = []
for user in all_users:
    n = user_count[user]
    mean = user_total[user] / n
    variance = user_square[user] / n - mean * mean
    if variance < 0:
        variance = 0
    raw_features.append([mean, math.log(1 + n), variance ** 0.5])

X = []
for i in range(m):
    X.append([0, 0, 0])
for j in range(3):
    column_sum = 0
    for row in raw_features:
        column_sum += row[j]
    mu = column_sum / m
    square_sum = 0
    for row in raw_features:
        square_sum += (row[j] - mu) ** 2
    sigma = (square_sum / m) ** 0.5
    for i in range(m):
        if sigma == 0:
            X[i][j] = 0.0
        else:
            X[i][j] = (raw_features[i][j] - mu) / sigma
time_features = time.perf_counter() - t0
print("Features built in", round(time_features, 2), "seconds")



results = []            
theory_rows = []        
offline_rows = []       
global_preds = {}
saved_sims = {}         
verify_users = targets[:3]
label_of = {}


fit_times = {}
if FIT_TIMES_FILE.exists():
    with open(FIT_TIMES_FILE, newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            fit_times[int(row[0])] = float(row[1])

for K in [0] + K_VALUES:

    if K == 0:
        methods = ["global"]
        source = ""
    else:
        methods = ["strict", "relaxed"]

       
        label_file = LABELS_DIR / ("labels_K" + str(K) + ".csv")
        if not label_file.exists():
            raise SystemExit("Missing " + str(label_file) + " (put Track C's labels there)")
        label_of = {}
        with open(label_file, newline="") as file:
            reader = csv.reader(file)
            next(reader)
            for row in reader:
                label_of[int(row[0])] = int(row[1])
        for user in all_users:
            if user not in label_of:
                raise ValueError("label file does not cover user " + str(user))
        invalid_labels = [
            (user, label_of[user]) for user in all_users
            if label_of[user] < 0 or label_of[user] >= K
        ]
        if invalid_labels:
            raise ValueError(
                f"Invalid cluster IDs in {label_file}; expected integers 0 to {K - 1}. "
                f"Examples: {invalid_labels[:5]}"
            )
        source = "Track C labels"
        fit_time = fit_times.get(K, 0.0)
        if K not in fit_times:
            print(f"Warning: no recorded K-means fit time for K={K}; Task 10 uses 0.0 seconds for that value.")

        sizes = [0] * K
        for user in all_users:
            sizes[label_of[user]] += 1
        if any(size == 0 for size in sizes):
            raise ValueError(
                f"The labels file for K={K} contains an empty cluster. "
                "Re-run K-means or remove this K value."
            )
        print()
        print("K =", K, "|", source, "| smallest/largest cluster:", min(sizes), "/", max(sizes))

        
        centroid_sum = []
        centroid_size = [0] * K
        for c in range(K):
            centroid_sum.append([0, 0, 0])
        for i in range(m):
            c = label_of[all_users[i]]
            centroid_size[c] += 1
            for j in range(3):
                centroid_sum[c][j] += X[i][j]
        centroids = []
        for c in range(K):
            centroids.append([centroid_sum[c][j] / centroid_size[c] for j in range(3)])
        nearest = []
        for c in range(K):
            best_distance = None
            best_cluster = None
            for d in range(K):
                if d == c:
                    continue
                distance = 0
                for j in range(3):
                    distance += (centroids[c][j] - centroids[d][j]) ** 2
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_cluster = d
            nearest.append(best_cluster)

        
        c_global = m * (m - 1) / 2
        c_cluster = 0
        mem_cluster = 0
        c_cross = 0
        mem_relaxed = 0
        for c in range(K):
            c_cluster += sizes[c] * (sizes[c] - 1) / 2
            mem_cluster += sizes[c] * sizes[c] * BYTES
            c_cross += sizes[c] * sizes[nearest[c]]
            mem_relaxed += sizes[c] * (sizes[c] + sizes[nearest[c]]) * BYTES
        c_relaxed = c_cluster + c_cross
        balanced = m / K
        c_balanced = K * balanced * (balanced - 1) / 2

        sorted_sizes = sorted(sizes)
        gini_top = 0
        for i in range(K):
            gini_top += (2 * (i + 1) - K - 1) * sorted_sizes[i]
        gini = gini_top / (K * m)
        mean_size = m / K
        size_square = 0
        for size in sizes:
            size_square += (size - mean_size) ** 2
        size_cv = (size_square / K) ** 0.5 / mean_size

        if c_global == 0:
            raise ValueError("At least two training users are required.")
        if c_cluster == 0 or c_relaxed == 0 or c_balanced == 0:
            raise ValueError(
                f"Cannot calculate comparison reduction for K={K}: "
                "there are too few users per cluster."
            )

        theory_rows.append({
            "K": K, "m": m, "min_size": min(sizes), "max_size": max(sizes),
            "max_share_percent": max(sizes) / m * 100,
            "C_global": c_global, "C_cluster": c_cluster, "C_relaxed_upper": c_relaxed,
            "reduction_cluster_percent": (1 - c_cluster / c_global) * 100,
            "factor_cluster": c_global / c_cluster,
            "reduction_relaxed_percent": (1 - c_relaxed / c_global) * 100,
            "factor_relaxed": c_global / c_relaxed,
            "C_cluster_if_balanced": c_balanced,
            "imbalance_inflation": c_cluster / c_balanced,
            "size_cv": size_cv, "gini": gini,
            "mem_global_full_GiB": m * m * BYTES / 2 ** 30,
            "mem_global_triangle_GiB": m * (m - 1) / 2 * BYTES / 2 ** 30,
            "mem_cluster_GiB": mem_cluster / 2 ** 30,
            "mem_relaxed_GiB": mem_relaxed / 2 ** 30})

        
        t0 = time.perf_counter()
        cluster_index = []
        for c in range(K):
            cluster_index.append({})
        for book in raters:
            for pair in raters[book]:
                c = label_of[pair[0]]
                if book not in cluster_index[c]:
                    cluster_index[c][book] = []
                cluster_index[c][book].append(pair)
        time_strict_build = time.perf_counter() - t0

        t0 = time.perf_counter()
        relaxed_index = []
        for c in range(K):
            joined = {}
            for book in cluster_index[c]:
                joined[book] = list(cluster_index[c][book])
            for book in cluster_index[nearest[c]]:
                if book not in joined:
                    joined[book] = []
                joined[book] = joined[book] + cluster_index[nearest[c]][book]
            relaxed_index.append(joined)
        time_relaxed_build = time.perf_counter() - t0

        offline_rows.append({
            "K": K, "feature_construction_s": time_features, "kmeans_fit_s": fit_time,
            "strict_index_build_s": time_strict_build,
            "relaxed_index_build_s": time_relaxed_build})

    for method in methods:

        best_total = None
        for repeat in range(REPEATS):
            time_sim = 0.0
            time_pred = 0.0
            comparisons = 0
            preds = {}

            for user in targets:
                if method == "global":
                    pool_index = raters
                    pool_size = m
                elif method == "strict":
                    c = label_of[user]
                    pool_index = cluster_index[c]
                    pool_size = sizes[c]
                
                else:
                    c = label_of[user]
                    pool_index = relaxed_index[c]
                    pool_size = sizes[c] + sizes[nearest[c]]
                comparisons += pool_size - 1

                
                t0 = time.perf_counter()
                common, dot, norm_b, norm_a = {}, {}, {}, {}
                for book in target_centered[user]:
                    ca = target_centered[user][book]
                    if book not in pool_index:
                        continue
                    for pair in pool_index[book]:
                        other = pair[0]
                        if other == user:
                            continue
                        cb = pair[1]
                        if other in common:
                            common[other] += 1
                            dot[other] += ca * cb
                            norm_b[other] += cb * cb
                            norm_a[other] += ca * ca
                        else:
                            common[other] = 1
                            dot[other] = ca * cb
                            norm_b[other] = cb * cb
                            norm_a[other] = ca * ca
                sim = {}
                for other in common:
                    denominator = (norm_a[other] * norm_b[other]) ** 0.5
                    if common[other] >= MIN_CO and denominator > 0:   
                        value = dot[other] / denominator
                        sim[other] = value * min(common[other], BETA) / BETA
                t1 = time.perf_counter()

                
                for pair in target_pairs[user]:
                    book, actual = pair[0], pair[1]
                    inside = []
                    outside = []
                    if book in pool_index:
                        for neighbour in pool_index[book]:
                            s = sim.get(neighbour[0])
                            if s is not None and s > 0:
                                if method == "relaxed" and label_of[neighbour[0]] != label_of[user]:
                                    if s >= OUTSIDE_MIN_SIM:
                                        outside.append((s, neighbour[1]))
                                else:
                                    inside.append((s, neighbour[1]))
                    outside.sort(reverse=True)
                    outside = outside[:MAX_OUTSIDE]
                    chosen = inside + outside
                    chosen.sort(reverse=True)
                    chosen = chosen[:K_NEIGHBORS]
                    if len(chosen) == 0:
                        predicted = None            
                    else:
                        top = 0
                        bottom = 0
                        for s, centered in chosen:
                            top += s * centered
                            bottom += s
                        predicted = user_mean[user] + top / bottom
                        predicted = min(5.0, max(1.0, predicted))
                    preds[(user, book)] = (actual, predicted)
                t2 = time.perf_counter()

                time_sim += t1 - t0
                time_pred += t2 - t1
                if method == "global" and repeat == 0 and user in verify_users:
                    saved_sims[user] = sim

            if best_total is None or time_sim + time_pred < best_total:
                best_total = time_sim + time_pred
                best_sim = time_sim
                best_pred = time_pred
                best_comparisons = comparisons
                best_preds = preds

        
        n_requested = len(best_preds)
        n_predicted = 0
        abs_sum = 0
        square_sum = 0
        for key in best_preds:
            actual, predicted = best_preds[key]
            if predicted is not None:
                n_predicted += 1
                abs_sum += abs(actual - predicted)
                square_sum += (actual - predicted) ** 2
        if n_requested == 0:
            raise ValueError("No eligible test pairs were found for the target users.")
        mae = abs_sum / n_predicted if n_predicted else None
        rmse = (square_sum / n_predicted) ** 0.5 if n_predicted else None
        coverage = n_predicted / n_requested * 100

        results.append({
            "method": method, "K": K, "target_users": len(targets),
            "similarity_comparisons": best_comparisons,
            "similarity_time_s": best_sim, "prediction_time_s": best_pred,
            "total_time_s": best_sim + best_pred,
            "n_requested": n_requested, "n_predicted": n_predicted,
            "coverage_percent": coverage,
            "MAE": mae, "RMSE": rmse,
            "label_source": source})
        print(method, "K =", K, "| similarity", round(best_sim, 3), "s | prediction",
              round(best_pred, 3), "s | coverage", round(coverage, 2),
              "% | MAE", "N/A" if mae is None else round(mae, 4), "| RMSE",
              "N/A" if rmse is None else round(rmse, 4))
        if method == "global":
            global_preds = best_preds
        else:
            if method == "strict":
                strict_preds = best_preds
            else:
                relaxed_preds = best_preds

    if K > 0:
        with open(OUT / ("predictions_K" + str(K) + ".csv"), "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["user_id", "book_id", "actual", "global_pred", "strict_pred", "relaxed_pred"])
            for key in sorted(strict_preds):
                writer.writerow([key[0], key[1], strict_preds[key][0], global_preds[key][1],
                                 strict_preds[key][1], relaxed_preds[key][1]])



rng = random.Random(SEED)
check_pairs = []
wanted_users = set(verify_users)
for user in verify_users:
    candidates = sorted(saved_sims[user])
    for other in rng.sample(candidates, min(20, len(candidates))):
        check_pairs.append((user, other))
        wanted_users.add(other)

R = cf_utils.build_matrix(train, n_users_total, n_items_total)
reference_sims = cf_utils.similarities(R)       # dense matrices: fine for 3,000 users
mcos, co_matrix = reference_sims["mcos"], reference_sims["co"]

worst_difference = 0
for pair in check_pairs:
    reference = cf_utils.discount(mcos[pair[0], pair[1]], co_matrix[pair[0], pair[1]], BETA)
    difference = abs(reference - saved_sims[pair[0]][pair[1]])
    if difference != difference:                   # NaN: cf_utils says undefined but we gave a value
        difference = float("inf")
    if difference > worst_difference:
        worst_difference = difference
print()
if check_pairs:
    print("Check against cf_utils.py on", len(check_pairs), "pairs: largest difference =", worst_difference)
    if worst_difference > 1e-9:
        raise ValueError("my similarity does not match cf_utils.py")
else:
    print("Similarity validation skipped: no comparable user pairs were found.")



global_row = results[0]
speed_rows = []
for row in results:
    if row["method"] == "global":
        continue
    for t in theory_rows:
        if t["K"] == row["K"]:
            theory = t
    if row["method"] == "strict":
        theory_reduction = theory["reduction_cluster_percent"]
        theory_factor = theory["factor_cluster"]
    else:
        theory_reduction = theory["reduction_relaxed_percent"]
        theory_factor = theory["factor_relaxed"]
    speed_rows.append({
        "method": row["method"], "K": row["K"],
        "theoretical_reduction_percent": theory_reduction,
        "theoretical_factor": theory_factor,
        "measured_comparison_reduction_percent":
            (1 - row["similarity_comparisons"] / global_row["similarity_comparisons"]) * 100
            if global_row["similarity_comparisons"] else None,
        "measured_similarity_time_reduction_percent":
            (1 - row["similarity_time_s"] / global_row["similarity_time_s"]) * 100
            if global_row["similarity_time_s"] else None,
        "measured_total_time_reduction_percent":
            (1 - row["total_time_s"] / global_row["total_time_s"]) * 100
            if global_row["total_time_s"] else None,
        "measured_total_speedup":
            global_row["total_time_s"] / row["total_time_s"] if row["total_time_s"] else None})

for row in offline_rows:
    for r in results:
        if r["K"] == row["K"] and r["method"] == "strict":
            strict_total = r["total_time_s"]
        if r["K"] == row["K"] and r["method"] == "relaxed":
            relaxed_total = r["total_time_s"]
    row["offline_total_strict_s"] = row["feature_construction_s"] + row["kmeans_fit_s"] + row["strict_index_build_s"]
    row["offline_total_relaxed_s"] = row["offline_total_strict_s"] + row["relaxed_index_build_s"]
    row["online_per_target_global_s"] = global_row["total_time_s"] / len(targets)
    row["online_per_target_strict_s"] = strict_total / len(targets)
    row["online_per_target_relaxed_s"] = relaxed_total / len(targets)
    saving = row["online_per_target_global_s"] - row["online_per_target_strict_s"]
    relaxed_saving = row["online_per_target_global_s"] - row["online_per_target_relaxed_s"]
    row["breakeven_targets_strict"] = (
        row["offline_total_strict_s"] / saving if saving > 0 else None
    )
    row["breakeven_targets_relaxed"] = (
        row["offline_total_relaxed_s"] / relaxed_saving if relaxed_saving > 0 else None
    )



tables_to_save = [
    ("theoretical_comparisons_and_memory.csv", theory_rows),
    ("runtime_accuracy_coverage.csv", results),
    ("theory_vs_measured_speedup.csv", speed_rows),
    ("offline_vs_online_cost.csv", offline_rows)]
for table in tables_to_save:
    if len(table[1]) == 0:
        continue
    with open(OUT / table[0], "w", newline="") as file:
        writer = csv.writer(file)
        names = list(table[1][0].keys())
        writer.writerow(names)
        for row in table[1]:
            line = []
            for name in names:
                line.append(row[name])
            writer.writerow(line)

with open(OUT / "run_configuration.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["users", "books", "train_ratings", "target_users", "eligible_test_pairs",
                     "BETA", "K_NEIGHBORS", "MAX_OUTSIDE", "OUTSIDE_MIN_SIM", "REPEATS",
                     "max_diff_vs_cf_utils"])
    writer.writerow([m, n_books, len(train_users), len(targets), n_pairs, BETA, K_NEIGHBORS,
                     MAX_OUTSIDE, OUTSIDE_MIN_SIM, REPEATS, worst_difference])



print()
print("Task 1-4: theoretical comparisons, C_global =", int(m * (m - 1) / 2))
for t in theory_rows:
    print("K", t["K"], ": C_cluster", int(t["C_cluster"]), ", reduction",
          round(t["reduction_cluster_percent"], 2), "%, factor", round(t["factor_cluster"], 2),
          ", relaxed reduction", round(t["reduction_relaxed_percent"], 2), "%")
print()
print("Task 6: theory vs measured (strict)")
for s in speed_rows:
    if s["method"] == "strict":
        print("K", s["K"], ": theory", round(s["theoretical_reduction_percent"], 2),
              "% | measured comparisons", round(s["measured_comparison_reduction_percent"], 2),
              "% | measured total time", round(s["measured_total_time_reduction_percent"], 2),
              "% | speedup", round(s["measured_total_speedup"], 2), "x (theory",
              round(s["theoretical_factor"], 2), "x)")
print()
print("Task 7: memory (GiB) global dense:", round(m * m * BYTES / 2 ** 30, 2))
for t in theory_rows:
    print("K", t["K"], ": strict", round(t["mem_cluster_GiB"], 2), ", relaxed", round(t["mem_relaxed_GiB"], 2))
print()
print("Task 10: offline vs online")
for o in offline_rows:
    breakeven = o["breakeven_targets_strict"]
    breakeven_text = "not reached" if breakeven is None else str(round(breakeven, 1))
    print("K", o["K"], ": offline", round(o["offline_total_strict_s"], 2), "s | online per target global",
          round(o["online_per_target_global_s"], 4), "s, strict", round(o["online_per_target_strict_s"], 4),
          "s | break-even", breakeven_text, "targets")



Ks = []
for t in theory_rows:
    Ks.append(t["K"])


plt.figure(figsize=(7, 4.5))
plt.axhline(theory_rows[0]["C_global"], color="black", linestyle="--", label="Global")
plt.plot(Ks, [t["C_cluster"] for t in theory_rows], "o-", label="Strict clustering")
plt.plot(Ks, [t["C_relaxed_upper"] for t in theory_rows], "s-", label="Boundary-relaxed (upper bound)")
plt.plot(Ks, [t["C_cluster_if_balanced"] for t in theory_rows], "^:", label="Strict, perfectly balanced")
plt.yscale("log")
plt.title("Theoretical number of similarity comparisons vs K")
plt.xlabel("Number of clusters K")
plt.ylabel("Pairwise comparisons (log scale)")
plt.legend()
plt.savefig(OUT / "fig1_theoretical_comparisons.png", dpi=200)
plt.close()


strict_speed = [s for s in speed_rows if s["method"] == "strict"]
plt.figure(figsize=(7, 4.5))
plt.plot(Ks, [s["theoretical_reduction_percent"] for s in strict_speed], "o-", label="Theoretical comparison reduction")
plt.plot(Ks, [s["measured_similarity_time_reduction_percent"] for s in strict_speed], "s-", label="Measured similarity-stage time reduction")
plt.plot(Ks, [s["measured_total_time_reduction_percent"] for s in strict_speed], "^-", label="Measured total time reduction")
plt.title("Strict clustering: theoretical vs measured reduction")
plt.xlabel("Number of clusters K")
plt.ylabel("Reduction compared with global CF (%)")
plt.legend(fontsize=8)
plt.savefig(OUT / "fig2_theory_vs_measured.png", dpi=200)
plt.close()


plt.figure(figsize=(7, 4.5))
plt.axhline(theory_rows[0]["mem_global_full_GiB"], color="black", linestyle="--", label="Global dense")
plt.plot(Ks, [t["mem_cluster_GiB"] for t in theory_rows], "o-", label="Strict, per-cluster dense")
plt.plot(Ks, [t["mem_relaxed_GiB"] for t in theory_rows], "s-", label="Relaxed, per-cluster dense")
plt.yscale("log")
plt.title("Estimated similarity-matrix memory (64-bit floats)")
plt.xlabel("Number of clusters K")
plt.ylabel("Memory (GiB, log scale)")
plt.legend()
plt.savefig(OUT / "fig3_memory.png", dpi=200)
plt.close()


plt.figure(figsize=(7, 4.5))
plt.plot(Ks, [t["imbalance_inflation"] for t in theory_rows], "o-")
plt.axhline(1, color="gray", linestyle=":")
plt.title("Extra comparisons caused by cluster imbalance")
plt.xlabel("Number of clusters K")
plt.ylabel("C_cluster / C_cluster if balanced")
plt.savefig(OUT / "fig4_cluster_imbalance.png", dpi=200)
plt.close()


plt.figure(figsize=(13, 4))
columns = [("MAE", "MAE"), ("RMSE", "RMSE"), ("coverage_percent", "Coverage (%)")]
for j in range(3):
    plt.subplot(1, 3, j + 1)
    if global_row[columns[j][0]] is not None:
        plt.axhline(global_row[columns[j][0]], color="black", linestyle="--", label="Global")
    plt.plot(Ks, [r[columns[j][0]] for r in results if r["method"] == "strict"], "o-", label="Strict")
    plt.plot(Ks, [r[columns[j][0]] for r in results if r["method"] == "relaxed"], "s-", label="Relaxed")
    plt.title(columns[j][1] + " vs K")
    plt.xlabel("Number of clusters K")
    plt.ylabel(columns[j][1])
    if j == 0:
        plt.legend()
plt.tight_layout()
plt.savefig(OUT / "fig5_accuracy_coverage_vs_K.png", dpi=200)
plt.close()


plt.figure(figsize=(7, 4.5))
plt.axhline(global_row["total_time_s"], color="black", linestyle="--", label="Global")
plt.plot(Ks, [r["total_time_s"] for r in results if r["method"] == "strict"], "o-", label="Strict")
plt.plot(Ks, [r["total_time_s"] for r in results if r["method"] == "relaxed"], "s-", label="Relaxed")
plt.yscale("log")
plt.title("Measured online time for the 30 target users vs K")
plt.xlabel("Number of clusters K")
plt.ylabel("Seconds (log scale)")
plt.legend()
plt.savefig(OUT / "fig6_runtime_vs_K.png", dpi=200)
plt.close()

print()
print("All results saved in", OUT)