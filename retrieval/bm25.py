
import bm25s
import json
from time import perf_counter
from utils import load_corpus, load_queries


def build_index(corpus):
    tokens = bm25s.tokenize(
        corpus["text"].tolist(),
        stopwords="en"
    )

    retriever = bm25s.BM25(
        k1=1.5,
        b=0.75,
        method="lucene"
    )

    retriever.index(tokens)

    return retriever


def search(retriever, corpus, query, k=10):
    tokens = bm25s.tokenize(
        [query],
        stopwords="en",
        show_progress=False
    )

    indices, scores = retriever.retrieve(
        tokens,
        k=k,
        show_progress=False
    )

    return [
        {
            "id": corpus.iloc[idx]["_id"],
            "title": corpus.iloc[idx]["title"],
            "score": float(score)
        }
        for idx, score in zip(indices[0], scores[0])
    ]


if __name__ == "__main__":
    corpus = load_corpus()
    queries = load_queries()

    start = perf_counter()
    retriever = build_index(corpus)
    print(f"Index build time: {perf_counter() - start:.2f} s")

    retriever.save("data/processed/bm25_index")

    rankings = {}

    for query in queries:
        rankings[query["_id"]] = search(
            retriever,
            corpus,
            query["text"]
        )

    with open("results/bm25_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)

    for query in queries[:3]:
        print(f"\nQuery: {query['text']}")

        for rank, result in enumerate(
            rankings[query["_id"]], 1
        ):
            print(
                f"{rank}. {result['title']} "
                f"({result['score']:.4f})"
            )
