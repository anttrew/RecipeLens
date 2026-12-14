import json
import pandas as pd


def load_corpus():
    return pd.read_parquet(
        "data/processed/corpus.parquet",
        columns=["_id", "title", "text"]
    )


def load_queries():
    with open("data/golden_set/queries.jsonl") as f:
        return [json.loads(line) for line in f]
