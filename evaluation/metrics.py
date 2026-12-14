
import math


def dcg(relevances, k=10):
    return sum(
        (2 ** rel - 1) / math.log2(rank + 1)
        for rank, rel in enumerate(relevances[:k], start=1)
    )


def ndcg(ranking, qrels, k=10):
    relevances = [
        qrels.get(doc_id, 0)
        for doc_id in ranking[:k]
    ]

    ideal = sorted(qrels.values(), reverse=True)[:k]

    actual_dcg = dcg(relevances, k)
    ideal_dcg = dcg(ideal, k)

    return actual_dcg / ideal_dcg if ideal_dcg else 0.0


def precision(ranking, qrels, k=10):
    relevant = sum(
        qrels.get(doc_id, 0) > 0
        for doc_id in ranking[:k]
    )

    return relevant / k


def average_precision(ranking, qrels, k=10):
    total_relevant = sum(rel > 0 for rel in qrels.values())

    if total_relevant == 0:
        return 0.0

    hits = 0
    score = 0.0

    for rank, doc_id in enumerate(ranking[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            hits += 1
            score += hits / rank

    return score / min(total_relevant, k)


def reciprocal_rank(ranking, qrels, k=10):
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1 / rank

    return 0.0
