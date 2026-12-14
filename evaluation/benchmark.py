
import json
import pandas as pd

from utils import load_queries
from evaluation.metrics import (
    ndcg,
    precision,
    average_precision,
    reciprocal_rank
)


def load_qrels():
    df = pd.read_csv(
        "data/golden_set/qrels.tsv",
        sep="\t"
    )

    return {
        qid: dict(zip(group["doc_id"], group["relevance"]))
        for qid, group in df.groupby("query_id")
    }


def evaluate(method, queries, qrels):
    with open(f"results/{method}_rankings.json") as f:
        rankings = json.load(f)

    rows = []

    for query in queries:
        qid = query["_id"]

        ranking = [
            doc["id"]
            for doc in rankings[qid]
        ]

        judgments = qrels[qid]

        rows.append({
            "method": method,
            "query_id": qid,
            "category": query["category"],
            "nDCG@10": ndcg(ranking, judgments),
            "AP@10": average_precision(ranking, judgments),
            "RR@10": reciprocal_rank(ranking, judgments),
            "P@10": precision(ranking, judgments),
            "Judged@10": sum(
                doc_id in judgments
                for doc_id in ranking[:10]
            ) / 10
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    queries = load_queries()
    qrels = load_qrels()

    methods = [
        "bm25",
        "dense",
        "hybrid",
        "flat",
        "pca_128",
        "ivf_64",
        "fp32",
        "int8"
        ]

    results = pd.concat(
        [evaluate(method, queries, qrels) for method in methods],
        ignore_index=True
    )

    metrics = [
        "nDCG@10", "AP@10", "RR@10",
        "P@10", "Judged@10"
    ]

    summary = results.groupby("method")[metrics].mean()

    summary = summary.rename(columns={
        "AP@10": "MAP@10",
        "RR@10": "MRR@10"
    })

    by_category = results.groupby(
        ["category", "method"]
    )[metrics].mean()

    print("\nOverall results:")
    print(summary.round(4).to_string())

    print("\nnDCG@10 by query category:")
    print(
        by_category["nDCG@10"]
        .unstack()
        .round(4)
        .to_string()
    )

    results.to_csv("results/per_query_metrics.csv", index=False)
    summary.to_csv("results/retrieval_metrics.csv")
    by_category.to_csv("results/category_metrics.csv")
