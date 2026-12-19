#  name: peter      Student ID: 223106175

import csv
import math
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent      
TRAIN = ROOT / "results" / "data" / "train_full.csv"      
OUT = ROOT / "results" / "section3_kmeans"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 425
K_LIST = [5, 10, 15, 20, 30, 50]
MAX_ITER = 100

if not TRAIN.exists():
    raise SystemExit("Run utils/data_prep.py first (it creates results/data/train_full.csv)")


count, total, total_sq = {}, {}, {}
with open(TRAIN, newline="") as f:
    for row in csv.DictReader(f):
        u, r = int(row["user_id"]), float(row["rating"])
        if u not in count:
            count[u] = 0
            total[u] = 0.0
            total_sq[u] = 0.0
        count[u] += 1
        total[u] += r
        total_sq[u] += r * r


user_ids = sorted(count)
m = len(user_ids)
mean_r, std_r, n_r = {}, {}, {}
raw = []
for u in user_ids:
    mean = total[u] / count[u]
    var = total_sq[u] / count[u] - mean * mean
    if var < 0:
        var = 0.0
    mean_r[u], std_r[u], n_r[u] = mean, var ** 0.5, count[u]
    raw.append([mean, math.log(1 + count[u]), var ** 0.5])
print("users to cluster (m):", m)

points = [[0.0, 0.0, 0.0] for _ in range(m)]
for j in range(3):
    mu = sum(row[j] for row in raw) / m
    sd = (sum((row[j] - mu) ** 2 for row in raw) / m) ** 0.5
    if sd == 0:
        sd = 1.0
    for i in range(m):
        points[i][j] = (raw[i][j] - mu) / sd


def dist2(a, b):
    return (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2

def kmeans(K):
    r = random.Random(SEED + K)               
    centroids = [list(points[i]) for i in r.sample(range(m), K)]
    labels = [-1] * m
    for it in range(1, MAX_ITER + 1):
        changed = 0
        for i in range(m):
            p = points[i]
            best, best_d = 0, dist2(p, centroids[0])
            for c in range(1, K):
                d = dist2(p, centroids[c])
                if d < best_d:
                    best, best_d = c, d
            if labels[i] != best:
                labels[i] = best
                changed += 1
        cnt = [0] * K
        sums = [[0.0, 0.0, 0.0] for _ in range(K)]
        for i in range(m):
            c = labels[i]
            cnt[c] += 1
            for j in range(3):
                sums[c][j] += points[i][j]
        for c in range(K):
            if cnt[c] > 0:
                centroids[c] = [sums[c][j] / cnt[c] for j in range(3)]
        for c in range(K):                    
            if cnt[c] == 0:
                far, far_d = 0, -1.0
                for i in range(m):
                    if cnt[labels[i]] > 1:
                        d = dist2(points[i], centroids[labels[i]])
                        if d > far_d:
                            far, far_d = i, d
                cnt[labels[far]] -= 1
                labels[far] = c
                cnt[c] = 1
                centroids[c] = list(points[far])
                changed += 1
        if changed == 0:
            break
    wcss = sum(dist2(points[i], centroids[labels[i]]) for i in range(m))
    return labels, wcss, it

def silhouette(labels, K):
    """exact silhouette over ALL users (m is small enough)"""
    total_s, used = 0.0, 0
    for i in range(m):
        sums = [0.0] * K
        cnt = [0] * K
        for j in range(m):
            if j != i:
                sums[labels[j]] += dist2(points[i], points[j]) ** 0.5
                cnt[labels[j]] += 1
        own = labels[i]
        if cnt[own] == 0:
            continue
        a = sums[own] / cnt[own]
        b = min(sums[c] / cnt[c] for c in range(K) if c != own and cnt[c] > 0)
        total_s += (b - a) / max(a, b)
        used += 1
    return total_s / used


eval_rows, fit_rows = [], []
for K in K_LIST:
    t0 = time.perf_counter()
    labels, wcss, iters = kmeans(K)
    fit_seconds = time.perf_counter() - t0
    sil = silhouette(labels, K)

    with open(OUT / f"labels_K{K}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "cluster"])
        for i in range(m):
            w.writerow([user_ids[i], labels[i]])

    size = [0] * K
    s_mean, s_n, s_std = [0.0] * K, [0.0] * K, [0.0] * K
    for i in range(m):
        c, u = labels[i], user_ids[i]
        size[c] += 1
        s_mean[c] += mean_r[u]; s_n[c] += n_r[u]; s_std[c] += std_r[u]
    with open(OUT / f"cluster_profiles_K{K}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "users", "mean_rating", "n_ratings", "rating_std"])
        for c in range(K):
            w.writerow([c, size[c], round(s_mean[c]/size[c], 4), round(s_n[c]/size[c], 2), round(s_std[c]/size[c], 4)])
    eval_rows.append([K, round(wcss, 2), round(sil, 4), iters, min(size), max(size)])
    fit_rows.append([K, round(fit_seconds, 4)])
    print(f"K={K:>2}  WCSS={wcss:>10.2f}  silhouette={sil:.4f}  iterations={iters}  smallest={min(size)}  largest={max(size)}  fit={fit_seconds:.2f}s")

with open(OUT / "kmeans_evaluation.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["K", "WCSS", "silhouette(all users)", "iterations", "smallest_cluster", "largest_cluster"])
    w.writerows(eval_rows)
with open(OUT / "kmeans_fit_times.csv", "w", newline="") as f:      
    w = csv.writer(f)
    w.writerow(["K", "fit_seconds"])
    w.writerows(fit_rows)
print("Saved labels, profiles, evaluation and fit times in", OUT)