
import io
import json
import time
import numpy as np
import pandas as pd
import torch
import faiss

from sentence_transformers import SentenceTransformer
from torch.ao.quantization import quantize_dynamic

from utils import load_queries


torch.set_num_threads(6)
torch.backends.quantized.engine = "x86"
faiss.omp_set_num_threads(6)

corpus = pd.read_parquet(
    "data/processed/corpus.parquet",
    columns=["_id", "title", "text"]
)

sample = corpus.sample(1000, random_state=42)

texts = sample["text"].tolist()

queries = load_queries()
query_texts = [q["text"] for q in queries]

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

model.eval()

quantized = quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8,
    inplace=False
)

quantized.eval()


def model_size(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1024**2


def benchmark_encoding(model, texts):
    model.encode(
        texts[:32],
        show_progress_bar=False
    )

    start = time.perf_counter()

    vectors = model.encode(
        texts,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    elapsed = time.perf_counter() - start

    return vectors, elapsed


results = []
vectors = {}
query_vectors = {}

for name, encoder in [
    ("fp32", model),
    ("int8", quantized)
]:
    print(f"\nBenchmarking {name}...", flush=True)

    doc_vectors, elapsed = benchmark_encoding(
        encoder, texts
    )

    q_vectors, query_time = benchmark_encoding(
        encoder, query_texts
    )

    vectors[name] = doc_vectors
    query_vectors[name] = q_vectors

    row = {
        "model": name,
        "size_mib": model_size(encoder),
        "encoding_time_s": elapsed,
        "docs_per_second": len(texts) / elapsed,
        "query_batch_time_s": query_time
    }

    results.append(row)

    print(pd.Series(row).to_string())


# Compare embeddings

similarities = np.sum(
    vectors["fp32"] * vectors["int8"],
    axis=1
)

print("\nEmbedding cosine similarity:")
print("Mean:", similarities.mean())
print("Min:", similarities.min())
print("Median:", np.median(similarities))


# Search using the existing full corpus index

embeddings = np.load(
    "data/processed/embeddings.npy",
    mmap_mode="r"
)

index = faiss.IndexFlatIP(384)

for offset in range(0, len(embeddings), 20000):
    batch = np.array(
        embeddings[offset:offset + 20000],
        dtype=np.float32
    )

    faiss.normalize_L2(batch)
    index.add(batch)

neighbors = {}

for name in ["fp32", "int8"]:
    q = np.ascontiguousarray(
        query_vectors[name],
        dtype=np.float32
    )

    faiss.normalize_L2(q)

    scores, ids = index.search(q, 10)

    neighbors[name] = ids

    rankings = {}

    for i, query in enumerate(queries):
        rankings[query["_id"]] = [
            {
                "id": corpus.iloc[idx]["_id"],
                "title": corpus.iloc[idx]["title"],
                "score": float(score)
            }
            for idx, score in zip(ids[i], scores[i])
        ]

    with open(f"results/{name}_rankings.json", "w") as f:
        json.dump(rankings, f, indent=2)

recall = np.mean([
    len(set(a) & set(b)) / 10
    for a, b in zip(
        neighbors["fp32"],
        neighbors["int8"]
    )
])

results[0]["mean_cosine"] = 1.0
results[1]["mean_cosine"] = float(similarities.mean())

results[0]["recall@10"] = 1.0
results[1]["recall@10"] = recall

results = pd.DataFrame(results)

results.to_csv(
    "results/quantization_metrics.csv",
    index=False
)

print("\nFinal results:")
print(results.round(4).to_string(index=False))
