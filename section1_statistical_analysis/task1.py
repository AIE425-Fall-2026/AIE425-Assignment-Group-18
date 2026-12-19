## Name: Hassan Mohamed Abdalhameed Abdalalim       Student ID: 223101187

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "ratings.csv"
OUT = ROOT / "results" / "section1_part1"

user_count, user_total = {}, {}
book_count, book_total = {}, {}
star_count = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
total_ratings = 0
total_stars = 0


with open(DATA, newline="") as file:
    reader = csv.reader(file)
    next(reader)                      
    for row in reader:
        user, book, rating = int(row[0]), int(row[1]), int(row[2])
        if user not in user_count:
            user_count[user] = 0
            user_total[user] = 0
        user_count[user] += 1
        user_total[user] += rating
        if book not in book_count:
            book_count[book] = 0
            book_total[book] = 0
        book_count[book] += 1
        book_total[book] += rating
        star_count[rating] += 1
        total_ratings += 1
        total_stars += rating
    

OUT.mkdir(parents=True, exist_ok=True)


def save_stats(filename, id_name, counts, totals):
    with open(OUT / filename, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([id_name, "count", "average"])
        for key in sorted(counts):
            writer.writerow([key, counts[key], totals[key] / counts[key]])


save_stats("t1_user_stats.csv", "user_id", user_count, user_total)
save_stats("t1_book_stats.csv", "book_id", book_count, book_total)

number_of_users = 0
for user in user_count:
    number_of_users += 1
number_of_books = 0
for book in book_count:
    number_of_books += 1

print("Users:", number_of_users)
print("Books:", number_of_books)
print("Ratings:", total_ratings)
print("Global average:", round(total_stars / total_ratings, 4))
print("Ratings per user:", round(total_ratings / number_of_users, 2))
print("Ratings per book:", round(total_ratings / number_of_books, 2))

with open(OUT / "t1_distribution.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["rating", "count", "percent"])
    for star in star_count:
        percent = star_count[star] / total_ratings * 100
        writer.writerow([star, star_count[star], percent])
        print(star, "stars:", star_count[star], "=", round(percent, 2), "%")


# Task 2: 
possible = number_of_users * number_of_books      
density = total_ratings / possible * 100          
sparsity = 100 - density                          

print()
print("Possible ratings (m x n):", possible)
print("Observed ratings:", total_ratings)
print("Density:", round(density, 4), "%")
print("Sparsity:", round(sparsity, 4), "%")
print("Density + Sparsity =", round(density + sparsity, 4))

with open(OUT / "t2_sparsity.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["users", "books", "ratings", "density_percent", "sparsity_percent"])
    writer.writerow([number_of_users, number_of_books, total_ratings, density, sparsity])

# Task 3: 
import matplotlib.pyplot as plt

stars = []
counts = []
for star in star_count:                 
    stars.append(star)
    counts.append(star_count[star])

mode_star = 1
for star in star_count:
    if star_count[star] > star_count[mode_star]:
        mode_star = star

plt.figure(figsize=(7, 4.5))
bars = plt.bar(stars, counts)
for i in range(len(stars)):
    percent = counts[i] / total_ratings * 100
    plt.text(stars[i], counts[i], f"{percent:.1f}%", ha="center", va="bottom")
plt.title("Rating frequency distribution (Good_books-10k dataset)")
plt.xlabel("Rating (stars)")
plt.ylabel("Number of ratings")
plt.savefig(OUT / "t3_rating_distribution.png", dpi=200)
plt.show()

print("Most frequent rating:", mode_star)
print("Ratings of 4 or 5:", round((star_count[4] + star_count[5]) / total_ratings * 100, 2), "%")
print("Ratings of 1 or 2:", round((star_count[1] + star_count[2]) / total_ratings * 100, 2), "%")    

# Task 4: 

pairs = []
for book in book_count:
    pairs.append((-book_count[book], book))
print("First 10 pairs (most rated first):", pairs[:10])
pairs.sort()                       
                      

top_n = number_of_books // 10
if number_of_books % 10 != 0:
    top_n += 1


top_ratings = 0
for i in range(top_n):
    top_ratings += -pairs[i][0]

share = top_ratings / total_ratings * 100

print()
print("Top 10% of books:", top_n)
print("Their ratings:", top_ratings, "of", total_ratings)
print("Share of all ratings:", round(share, 2), "%")
print("Most rated book:", pairs[0][1], "with", -pairs[0][0], "ratings")
print("Smallest count inside the top group:", -pairs[top_n - 1][0])

with open(OUT / "t4_top10pct_items.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["rank", "book_id", "count"])
    for i in range(top_n):
        writer.writerow([i + 1, pairs[i][1], -pairs[i][0]])


# Task 5:
user_average = {}
for user in user_count:
    user_average[user] = user_total[user] / user_count[user]


sum_of_averages = 0
for user in user_average:
    sum_of_averages += user_average[user]
centre = sum_of_averages / number_of_users


sum_squares = 0
for user in user_average:
    difference = user_average[user] - centre
    sum_squares += difference * difference
spread = (sum_squares / number_of_users) ** 0.5


low_limit = centre - spread
high_limit = centre + spread


category = {}
group_size = {"strict": 0, "moderate": 0, "generous": 0}
for user in user_average:
    if user_average[user] < low_limit:
        category[user] = "strict"
    elif user_average[user] > high_limit:
        category[user] = "generous"
    else:
        category[user] = "moderate"
    group_size[category[user]] += 1

print()
print("Centre:", round(centre, 4), " Spread:", round(spread, 4))
print("Strict if average <", round(low_limit, 4))
print("Generous if average >", round(high_limit, 4))
for name in group_size:
    print(name, ":", group_size[name], "users,",
          round(group_size[name] / number_of_users * 100, 2), "%")

with open(OUT / "t5_user_categories.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["user_id", "average", "category"])
    for user in sorted(user_average):
        writer.writerow([user, user_average[user], category[user]])


print()
group_activity = {"strict": 0, "moderate": 0, "generous": 0}
group_rating_sum = {"strict": 0, "moderate": 0, "generous": 0}
for user in user_count:
    name = category[user]
    group_activity[name] += user_count[user]
    group_rating_sum[name] += user_average[user]

with open(OUT / "t6_category_comparison.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["category", "users", "percent", "avg_rating", "avg_ratings_per_user"])
    for name in ["strict", "moderate", "generous"]:
        users_here = group_size[name]
        percent = users_here / number_of_users * 100
        avg_rating = group_rating_sum[name] / users_here
        avg_activity = group_activity[name] / users_here
        print(name, ":", users_here, "users,", round(percent, 2), "%, avg rating",
              round(avg_rating, 4), ", ratings per user", round(avg_activity, 2))
        writer.writerow([name, users_here, percent, avg_rating, avg_activity])


sum_x = 0
sum_y = 0
for user in user_count:
    sum_x += user_count[user]
    sum_y += user_average[user]
mean_x = sum_x / number_of_users
mean_y = sum_y / number_of_users

sum_xy = 0
sum_xx = 0
sum_yy = 0
for user in user_count:
    dx = user_count[user] - mean_x
    dy = user_average[user] - mean_y
    sum_xy += dx * dy
    sum_xx += dx * dx
    sum_yy += dy * dy

r = sum_xy / (sum_xx * sum_yy) ** 0.5
slope = sum_xy / sum_xx
intercept = mean_y - slope * mean_x

print()
print("Mean ratings per user:", round(mean_x, 2), " Mean of user averages:", round(mean_y, 4))
print("Correlation r:", round(r, 4), " r squared:", round(r * r, 4))
print("Slope per extra rating:", round(slope, 6), " per 100 ratings:", round(slope * 100, 4))

xs = []
ys = []
for user in user_count:
    xs.append(user_count[user])
    ys.append(user_average[user])

x_min = min(xs)
x_max = max(xs)
plt.figure(figsize=(7, 4.5))
plt.scatter(xs, ys, s=6, alpha=0.4)
plt.plot([x_min, x_max], [intercept + slope * x_min, intercept + slope * x_max],
         color="black", label="best-fit line (r = " + str(round(r, 3)) + ")")
plt.title("User activity versus average rating (Good_books-10k dataset)")
plt.xlabel("Number of ratings by the user")
plt.ylabel("Average rating of the user")
plt.legend()
plt.savefig(OUT / "t7_activity_vs_mean.png", dpi=200)
plt.show()




# TASK 8: 
candidate_ids = set()                   
for user in user_count:
    if user_count[user] >= 100 and abs(user_average[user] - centre) <= 0.005:
        candidate_ids.add(user)

history = {}                            
with open(DATA, newline="") as file:
    reader = csv.reader(file)
    next(reader)
    for row in reader:
        user, book, rating = int(row[0]), int(row[1]), int(row[2])
        if user in candidate_ids:
            if user not in history:
                history[user] = {}
            history[user][book] = rating


user_spread = {}
for user in history:
    total_sq = 0
    for book in history[user]:
        d = history[user][book] - user_average[user]
        total_sq += d * d
    user_spread[user] = (total_sq / user_count[user]) ** 0.5


candidates = []
for user in history:
    candidates.append((user_spread[user], user))
candidates.sort()                       
chosen = [candidates[0][1], candidates[len(candidates) // 2][1], candidates[-1][1]]

print()
print("Candidates found:", len(candidates))
for user in chosen:
    star_list = [0, 0, 0, 0, 0]         
    for book in history[user]:
        star_list[history[user][book] - 1] += 1
    print("User", user, ": ratings", user_count[user],
          ", average", round(user_average[user], 4),
          ", std", round(user_spread[user], 4),
          ", counts of 1..5 stars", star_list)


print("Pairs: users, common books, Jaccard, mean abs difference on common books")
with open(OUT / "t8_three_users.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["user_a", "user_b", "common_books", "jaccard", "mean_abs_diff"])
    for a, b in [(0, 1), (0, 2), (1, 2)]:           
        A, B = history[chosen[a]], history[chosen[b]]
        common = 0
        diff_sum = 0
        for book in A:
            if book in B:               
                common += 1
                diff_sum += abs(A[book] - B[book])
        union = len(A) + len(B) - common            
        jaccard = common / union
        mean_diff = diff_sum / common if common > 0 else "undefined"
        print(chosen[a], chosen[b], common, round(jaccard, 4), mean_diff)
        writer.writerow([chosen[a], chosen[b], common, jaccard, mean_diff])