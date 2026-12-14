
import json
from collections import defaultdict


def rrf(rankings, k=60, top_k=10):
    scores = defaultdict(float)
    titles = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            doc_id = doc["id"]
            scores[doc_id] += 1 / (k + rank)
            titles[doc_id] = doc["title"]

    ranked = sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], doc_id)
    )[:top_k]

    return [
        {
            "id": doc_id,
            "title": titles[doc_id],
            "score": scores[doc_id]
        }
        for doc_id in ranked
    ]


if __name__ == "__main__":
    with open("results/bm25_rankings.json") as f:
        bm25 = json.load(f)

    with open("results/dense_rankings.json") as f:
        dense = json.load(f)

    hybrid = {
        qid: rrf([bm25[qid], dense[qid]])
        for qid in bm25
    }

    with open("results/hybrid_rankings.json", "w") as f:
        json.dump(hybrid, f, indent=2)

    for qid in list(hybrid)[:3]:
        print(f"\nQuery: {qid}")

        for rank, doc in enumerate(hybrid[qid], 1):
            print(f"{rank}. {doc['title']} ({doc['score']:.4f})")
