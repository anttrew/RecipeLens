
import pandas as pd

annotations = pd.read_csv(
    "data/golden_set/annotations.csv"
)

assert annotations["relevance"].notna().all()
assert annotations["relevance"].isin([0, 1, 2]).all()

qrels = annotations[
    ["query_id", "doc_id", "relevance"]
].copy()

qrels["relevance"] = qrels["relevance"].astype(int)

qrels.to_csv(
    "data/golden_set/qrels.tsv",
    sep="\t",
    index=False
)

print("Queries:", qrels["query_id"].nunique())
print("Judgments:", len(qrels))
print(qrels["relevance"].value_counts().sort_index())
