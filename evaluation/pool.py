
import json
import random
import pandas as pd

from utils import load_queries


def build_pool():
    queries = load_queries()

    rankings = []

    for method in ["bm25", "dense", "hybrid"]:
        with open(f"results/{method}_rankings.json") as f:
            rankings.append(json.load(f))

    corpus = pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=["_id", "title", "ingredients", "directions"]
    ).set_index("_id")

    rng = random.Random(42)
    pool = []

    for query in queries:
        qid = query["_id"]

        doc_ids = sorted({
            doc["id"]
            for ranking in rankings
            for doc in ranking[qid]
        })

        rng.shuffle(doc_ids)

        for doc_id in doc_ids:
            doc = corpus.loc[doc_id]

            pool.append({
                "query_id": qid,
                "query": query["text"],
                "category": query["category"],
                "doc_id": doc_id,
                "title": doc["title"],
                "ingredients": "; ".join(doc["ingredients"]),
                "directions": " ".join(doc["directions"]),
                "relevance": ""
            })

    return pd.DataFrame(pool)


if __name__ == "__main__":
    pool = build_pool()

    pool.to_csv(
        "data/golden_set/annotation_pool.csv",
        index=False
    )

    print("Total query-document pairs:", len(pool))
    print("Unique documents:", pool["doc_id"].nunique())

    print("\nDocuments per query:")
    print(pool.groupby("query_id").size().describe())

    print("\nDocuments per category:")
    print(pool.groupby("category").size())
