
import pandas as pd
import matplotlib.pyplot as plt

summary = pd.read_csv(
    "results/retrieval_metrics.csv",
    index_col=0
)

per_query = pd.read_csv(
    "results/per_query_metrics.csv"
)

categories = pd.read_csv(
    "results/category_metrics.csv"
)

# Overall retrieval quality

ax = summary.drop(columns="Judged@10").T.plot(
    kind="bar",
    figsize=(10, 5),
    rot=0
)

ax.set_ylabel("Score")
ax.set_ylim(0, 1)
ax.set_title("Retrieval quality comparison")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig("results/retrieval_comparison.png", dpi=180)
plt.close()

# Quality by query category

pivot = categories.pivot(
    index="category",
    columns="method",
    values="nDCG@10"
)

ax = pivot.plot(
    kind="bar",
    figsize=(11, 5),
    rot=0
)

ax.set_ylabel("nDCG@10")
ax.set_ylim(0, 1)
ax.set_title("Retrieval quality by query category")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
plt.savefig("results/category_comparison.png", dpi=180)
plt.close()

# Per-query distribution

per_query.boxplot(
    column="nDCG@10",
    by="method",
    figsize=(8, 5)
)

plt.suptitle("")
plt.title("Per-query nDCG@10 distribution")
plt.ylabel("nDCG@10")
plt.xlabel("Retrieval method")
plt.ylim(0, 1.05)

plt.tight_layout()
plt.savefig("results/ndcg_distribution.png", dpi=180)
plt.close()
