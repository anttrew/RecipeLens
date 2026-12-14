import bm25s
import faiss
import numpy as np
import torch

from time import perf_counter
from sentence_transformers import SentenceTransformer, CrossEncoder

from utils import load_corpus
from retrieval.bm25 import search as bm25_search
from retrieval.hybrid import rrf
from retrieval.reranker import rerank


class RecipeSearch:
    def __init__(self):
        torch.set_num_threads(6)
        faiss.omp_set_num_threads(6)

        self.corpus = load_corpus()

        self.positions = {
            doc_id: i
            for i, doc_id in enumerate(self.corpus["_id"])
        }

        self.bm25 = bm25s.BM25.load(
            "data/processed/bm25_index",
            mmap=True
        )

        self.index = faiss.read_index(
            "data/processed/ivf_index.faiss"
        )

        self.index.nprobe = 32

        model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

        model.eval()

        torch.backends.quantized.engine = "x86"

        self.encoder = torch.ao.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear},
            dtype=torch.qint8,
            inplace=True
        )

        self.cross_encoder = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            max_length=256,
            device="cpu"
        )

        assert self.index.ntotal == len(self.corpus)

    def lexical(self, query, k=100):
        return bm25_search(
            self.bm25,
            self.corpus,
            query,
            k=k
        )

    def dense(self, query, k=100):
        vector = self.encoder.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False
        )

        vector = np.ascontiguousarray(
            vector, dtype=np.float32
        )

        faiss.normalize_L2(vector)

        scores, indices = self.index.search(vector, k)

        return [
            {
                "id": self.corpus.iloc[idx]["_id"],
                "title": self.corpus.iloc[idx]["title"],
                "score": float(score)
            }
            for idx, score in zip(indices[0], scores[0])
            if idx >= 0
        ]

    def document(self, doc_id):
        return self.corpus.iloc[self.positions[doc_id]]

    def search(self, query, method="hybrid_ce"):
        timings = {}
        start = perf_counter()

        if method in ["bm25", "hybrid", "hybrid_ce"]:
            t = perf_counter()
            lexical = self.lexical(query)
            timings["BM25"] = perf_counter() - t

        if method in ["dense", "hybrid", "hybrid_ce"]:
            t = perf_counter()
            dense = self.dense(query)
            timings["Dense"] = perf_counter() - t

        if method == "bm25":
            ranking = lexical[:10]

        elif method == "dense":
            ranking = dense[:10]

        elif method in ["hybrid", "hybrid_ce"]:
            t = perf_counter()

            ranking = rrf(
                [lexical, dense],
                k=60,
                top_k=50
            )

            timings["RRF"] = perf_counter() - t

            if method == "hybrid_ce":
                t = perf_counter()

                pairs = [
                    (query, self.document(doc["id"])["text"])
                    for doc in ranking
                ]

                predictions = self.cross_encoder.predict(
                    pairs,
                    batch_size=16,
                    show_progress_bar=False
                )

                scores = {
                    doc["id"]: float(score)
                    for doc, score in zip(ranking, predictions)
                }

                ranking = rerank(ranking, scores)

                timings["Cross-encoder"] = perf_counter() - t

            else:
                ranking = ranking[:10]

        else:
            raise ValueError(f"Unknown method: {method}")

        timings["Total"] = perf_counter() - start

        return ranking, timings