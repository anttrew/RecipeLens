import json
import pandas as pd

from utils import load_queries


if __name__ == "__main__":
    metrics = pd.read_csv(
        "results/per_query_metrics.csv"
    )

    annotations = pd.read_csv(
        "data/golden_set/annotations.csv"
    )

    queries = pd.DataFrame(load_queries()).rename(
        columns={"_id": "query_id", "text": "query"}
    )

    scores = metrics.pivot(
        index="query_id",
        columns="method",
        values="nDCG@10"
    ).reset_index()

    scores = scores.merge(
        queries[["query_id", "query", "category"]],
        on="query_id"
    )

    scores["ce_gain"] = (
        scores["hybrid_ce_50"] - scores["hybrid_100"]
    )

    scores["gain_over_dense"] = (
        scores["hybrid_ce_50"] - scores["dense"]
    )

    columns = [
        "query_id",
        "query",
        "category",
        "bm25",
        "dense",
        "hybrid_100",
        "hybrid_ce_50",
        "ce_gain",
        "gain_over_dense"
    ]

    worst = scores.nsmallest(5, "hybrid_ce_50")
    improved = scores.nlargest(5, "ce_gain")
    degraded = scores.nsmallest(5, "ce_gain")

    print("\nWorst queries:")
    print(worst[columns].round(4).to_string(index=False))

    print("\nLargest CE improvements:")
    print(improved[columns].round(4).to_string(index=False))

    print("\nLargest CE degradations:")
    print(degraded[columns].round(4).to_string(index=False))

    scores[columns].to_csv(
        "results/query_error_analysis.csv",
        index=False
    )

    with open("results/hybrid_ce_50_rankings.json") as f:
        rankings = json.load(f)

    relevance = annotations.set_index(
        ["query_id", "doc_id"]
    )["relevance"].to_dict()

    errors = []

    for _, query in worst.iterrows():
        qid = query["query_id"]

        print(f"\nQuery: {query['query']}")
        print(f"nDCG@10: {query['hybrid_ce_50']:.4f}")

        for rank, doc in enumerate(rankings[qid][:10], 1):
            rel = relevance.get((qid, doc["id"]), -1)

            print(
                f"{rank:2d}. "
                f"[rel={rel}] {doc['title']}"
            )

            if rel == 0:
                errors.append({
                    "query_id": qid,
                    "query": query["query"],
                    "category": query["category"],
                    "rank": rank,
                    "doc_id": doc["id"],
                    "title": doc["title"],
                    "relevance": rel
                })

    pd.DataFrame(errors).to_csv(
        "results/retrieval_errors.csv",
        index=False
    )