# AIE425 Intelligent Recommender Systems, Fall 2026/27
## Assignment 1: Neighborhood CF & Clustering in CF (Group 18)

| Student ID | Full name | Track | Parts led |
|---|---|---|---|
| 223101187 | Hassan Mohamed Abdalhameed Abdalalim | A | Section 1 Part 1; Section 3 Part 3 |
| [Member 2 ID] | [Member 2 name] | B | Section 1 Part 2; Section 3 Part 2 |
| 223106175 | Peter Abdelmasih | C | Section 2 Part 1; Section 3 Part 1 |
| Whole group | | D | Section 2 Part 2; Section 3 Part 4; integration |

This repository investigates whether a higher similarity score necessarily gives a more accurate, reliable and efficient recommendation. It covers statistical analysis of ratings, user-based and item-based neighborhood CF with significance weighting, and K-means clustering-assisted CF.

---

## 1. Dataset

| Property | Value |
|---|---|
| Name | Goodbooks-10k |
| Source | https://github.com/zygmuntz/goodbooks-10k |
| File used | `dataset/ratings.csv` (columns: `user_id`, `book_id`, `rating`) |
| Users | 53,424 |
| Items (books) | 10,000 |
| Ratings | 5,976,479 |
| Rating scale | 1 to 5 (integers) |
| Density / sparsity | 1.1187% / 98.8813% |
| Global mean rating | 3.9199 |

**How to download.** Download `ratings.csv` from the repository above (it is in the `goodbooks-10k` repo, or in the release assets) and place it in `dataset/ratings.csv`. If the file is too large for the submission, it is not committed and this link is the data source.

**Cleaning.** There were no invalid ratings and no duplicate (user, book) pairs, so no records were removed. If duplicates exist, the rule is to keep the last rating of the pair.

**Sampling.** The neighborhood and clustering experiments (Sections 2 and 3) run on a random sample of **3,000 users** (seed 425) with all of their ratings: 336,227 ratings on 9,986 books (density 1.12%, mean rating 3.930). This is above the minimum requirements (1,000 users, 500 items, 100,000 ratings). Section 1 statistics use the full dataset.

## 2. Experimental protocol

- **Random seed:** 425 everywhere.
- **Test set:** 20% of every user's ratings, and every test user and test item still appears in training (67,211 ratings).
- **Validation set:** 20% of the remaining training data (53,749 ratings), used only to choose parameters. `train_sub` (215,267 ratings) is used while choosing; models are refitted on `train_full` (269,016 ratings) for the final test.
- **Target users:** 30 users with at least 20 training and 10 eligible test ratings, 10 each from low, medium and high activity (terciles of the number of training ratings).
- **Metrics:** MAE and RMSE on successful predictions, and coverage = |P| / |E| x 100, always reported together.
- **Missing values:** a missing rating is never treated as zero. Undefined similarities (fewer than 2 co-rated items, zero variance) are NaN and are skipped.

## 3. Repository structure

```
AIE425-Assignment-Group18/
├── dataset/                          ratings.csv
├── section1_statistical_analysis/    Track A (Part 1) and Track B (Part 2)
├── section2_neighborhood_cf/
│   ├── user_based/                   user_based_cf.py                (Track C)
│   ├── item_based/                   item-based CF                   (Track D)
│   └── significance_weighting/       significance_weighting.py       (Track C)
├── section3_clustering_cf/
│   ├── kmeans/                       kmeans_clustering.py            (Track C)
│   ├── neighbor_preservation/        missing-neighbor problem        (Track B)
│   └── complexity/                   section3_part3.py               (Track A)
├── utils/                            shared code (data_prep, cf_utils, ...)
├── results/                          all generated tables, figures and JSON files
├── report/                           final report (PDF and Word)
├── README.md
└── requirements.txt
```

[Edit the file names in the folders above so they match the final repository.]

## 4. Requirements and setup

Python 3.10 or newer, developed and run in Visual Studio Code (not Jupyter or Colab).

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` should contain at least:

```
numpy
pandas
scipy
matplotlib
```

[Add exact version numbers from `pip freeze` for the packages you use.]

## 5. How to run

All paths in the code are relative to the file location, so run each script from its own folder. Run the steps **in this order**, because later steps read the results of earlier ones.

| Step | Script | What it does | Main outputs in `results/` |
|---|---|---|---|
| 0 | `utils/data_prep.py` | Cleans data, samples users, creates the train/validation/test split and the 30 target users | split files, `target_users.csv` |
| 1 | `section1_statistical_analysis/task1.py` | Section 1 Part 1: counts, sparsity, rating distribution, top 10% items, user categories, activity vs mean, three look-alike users | `section1_part1/` |
| 2 | Section 1 Part 2 script | Co-rating evidence, Jaccard, raw cosine vs overlap | `section1_part2/` |
| 3 | `section2_neighborhood_cf/user_based/user_based_cf.py` | Case studies 1 to 3: three similarities, discount factor, neighborhood size; writes `best_config.json` | `section2_user_based/` |
| 4 | `section2_neighborhood_cf/significance_weighting/significance_weighting.py` | Overlap distribution, beta selection on validation, neighbors replaced, negative-similarity study | `case2/` |
| 5 | Item-based CF script | Adjusted cosine, item-pair discounting, user-based vs item-based comparison | `section2_item_based/` |
| 6 | `section3_clustering_cf/kmeans/kmeans_clustering.py` | Features, z-score, K-means from scratch for K = 5 to 50, WCSS, silhouette, clustered vs global CF | `section3_kmeans/` |
| 7 | Neighbor preservation script | NP@10, five lowest users, boundary relaxation | `section3_neighbor_preservation/` |
| 8 | `section3_clustering_cf/complexity/section3_part3.py` | Theoretical comparisons, memory, measured runtime, strict vs relaxed clustering, offline vs online cost | `section3_part3/` |

Example:

```bash
cd section1_statistical_analysis
python task1.py
```

**Dependencies between steps**

- Steps 3 to 8 need the split and target users from step 0.
- Step 6 needs `best_config.json` from step 3 (it reads the best beta and k for mean-centered cosine).
- Step 8 needs the cluster label files `labels_K{K}.csv` and `kmeans_fit_times.csv` in `results/section3_kmeans/`, produced by step 6.

## 6. Methods and conventions

- **Raw cosine:** sum(r_u r_v) / sqrt(sum r_u² sum r_v²) over co-rated items.
- **Mean-centered cosine:** the same formula after subtracting each user's mean over **all** training ratings.
- **Pearson:** means taken over the **co-rated** items of the pair; zero variance gives NaN.
- **Eligible neighbor:** at least 2 co-rated items with the target, positive similarity, and has rated the target item. `k` is the maximum number of neighbors, not a guaranteed number.
- **Prediction:** raw cosine uses sum(s r_vi) / sum(s); the other two use mu_u + sum(s (r_vi − mu_v)) / sum(|s|). Predictions are clipped to [1, 5].
- **Significance weighting:** DS = sim x min(n_co, beta) / beta, tested for beta in {5, 10, 20, 40}, chosen on validation data (smallest MAE among settings whose coverage is within 2 points of the best).
- **Clustering features:** [mean rating, log(1 + number of ratings), rating standard deviation] from training data only, z-scored with population standard deviation (divide by N). K-means and the silhouette score are implemented from scratch (NumPy), 10 restarts per K, seeds 425 to 434.
- **Cost:** C_global = m(m−1)/2 and C_cluster = sum m_c(m_c−1)/2. The theoretical reduction and the measured runtime reduction are reported separately.

## 7. Key results

| Item | Result |
|---|---|
| Rating distribution | Mode 4 stars; 68.97% of ratings are 4 or 5 (left-skewed, J-like) |
| Popularity | Top 10% of books hold 53.2% of ratings |
| User categories (mean ± 1 std of user means) | Strict 14.83%, moderate 69.31%, generous 15.86% |
| Activity vs mean rating | r = −0.0825 (very weak) |
| Best user-based setting (validation) | Mean-centered cosine, beta = 20, k = 40 (MAE 0.6716, coverage 98.10%); k = 20 gives almost the same MAE |
| K-means choice | K = 15 (elbow and highest silhouette agree, silhouette 0.2372) |
| Global vs clustered CF (K = 15) | MAE 0.6599 vs 0.7308; coverage 98.97% vs 78.08% |
| Comparison reduction (K = 15) | 91.9% fewer pairs (4,498,500 to 364,385); similarity time 2.33 s to 0.17 s |

[Add the item-based, neighbor-preservation, boundary-relaxation and final-recommendation results from Tracks B and D.]

## 8. Reproducibility notes

- Every number in the report is produced by code in this repository and saved in `results/`.
- Intermediate calculations keep full precision; tables show rounded values.
- Results depend on seed 425 and on the sample of 3,000 users, so they may differ on the full 53,424 users.

## 9. Use of AI assistance

[Edit this section to state honestly what assistance was used, for example an AI assistant for explaining concepts, debugging and wording. The assignment requires this acknowledgment, and each student remains responsible for the correctness and originality of their work.]
