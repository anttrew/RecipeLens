
import json
import random
import pandas as pd

from utils import load_queries


annotations = pd.read_csv(
    "data/golden_set/annotations.csv"
)

known = set(zip(
    annotations["query_id"],
    annotations["doc_id"]
))

queries = {
    q["_id"]: q for q in load_queries()
}

methods = [
    "flat",
    "pca_128",
    "ivf_64",
    "fp32",
    "int8"
]

missing = set()

for method in methods:
    with open(f"results/{method}_rankings.json") as f:
        rankings = json.load(f)

    for qid, docs in rankings.items():
        for doc in docs:
            pair = (qid, doc["id"])

            if pair not in known:
                missing.add(pair)

corpus = pd.read_parquet(
    "data/processed/corpus.parquet",
    columns=[
        "_id",
        "title",
        "ingredients",
        "directions"
    ]
).set_index("_id")

rows = []

for qid, doc_id in sorted(missing):
    query = queries[qid]
    doc = corpus.loc[doc_id]

    rows.append({
        "query_id": qid,
        "query": query["text"],
        "category": query["category"],
        "doc_id": doc_id,
        "title": doc["title"],
        "ingredients": doc["ingredients"],
        "directions": doc["directions"],
        "relevance": None
    })

random.Random(42).shuffle(rows)

new_pool = pd.DataFrame(rows)

new_pool.to_csv(
    "data/golden_set/extension_pool.csv",
    index=False
)

print("Existing judgments:", len(annotations))
print("New pairs:", len(new_pool))
print("Total pairs:", len(annotations) + len(new_pool))

print("\nNew pairs by category:")
print(new_pool["category"].value_counts())
