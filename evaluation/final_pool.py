import json
import random
import pandas as pd

from pathlib import Path
from utils import load_queries


if __name__ == "__main__":
    annotations = pd.read_csv(
        "data/golden_set/annotations.csv"
    )

    queries = {
        q["_id"]: q
        for q in load_queries()
    }

    known = set(zip(
        annotations["query_id"],
        annotations["doc_id"]
    ))

    methods = [
        "tfidf",
        "bm25_100",
        "dense_100",
        "hybrid_100",
        "bm25_ce_100",
        "dense_ce_100",
        "hybrid_ce_20",
        "hybrid_ce_50",
        "hybrid_ce_100",
        "pq_24",
        "pq_48",
        "pq_96",
        "ivfpq_8",
        "ivfpq_32",
        "ivfpq_64"
    ]

    methods += [
        path.stem.removesuffix("_rankings")
        for path in sorted(
            Path("results").glob(
                "optimized_*_rankings.json"
            )
        )
    ]

    missing = set()

    print("Annotation coverage:\n")

    for method in methods:
        with open(
            f"results/{method}_rankings.json"
        ) as f:
            rankings = json.load(f)

        pairs = {
            (qid, doc["id"])
            for qid, ranking in rankings.items()
            for doc in ranking[:10]
        }

        new_pairs = pairs - known

        missing.update(new_pairs)

        print(
            f"{method:28s} "
            f"{len(pairs & known):3d}/{len(pairs)} judged, "
            f"{len(new_pairs):3d} new"
        )

    corpus = pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=[
            "_id",
            "title",
            "ingredients",
            "directions"
        ]
    )

    ids = {doc_id for _, doc_id in missing}

    documents = (
        corpus[corpus["_id"].isin(ids)]
        .set_index("_id")
    )

    pairs = sorted(missing)

    random.Random(42).shuffle(pairs)

    rows = []

    for qid, doc_id in pairs:
        query = queries[qid]
        doc = documents.loc[doc_id]

        rows.append({
            "query_id": qid,
            "query": query["text"],
            "category": query["category"],
            "doc_id": doc_id,
            "title": doc["title"],
            "ingredients": doc["ingredients"],
            "directions": doc["directions"],
            "relevance": ""
        })

    pool = pd.DataFrame(rows)

    pool.to_csv(
        "data/golden_set/final_pool.csv",
        index=False
    )

    print("\nPool statistics:")
    print(f"Existing judgments: {len(known)}")
    print(f"New pairs: {len(pool)}")
    print(f"Total judgments: {len(known) + len(pool)}")

    print("\nNew pairs by category:")
    print(pool["category"].value_counts())