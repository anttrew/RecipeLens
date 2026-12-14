import numpy as np
import pandas as pd


def paired_test(a, b, n=10000, seed=42):
    rng = np.random.default_rng(seed)

    differences = a - b
    observed = differences.mean()

    signs = rng.choice(
        [-1, 1],
        size=(n, len(differences))
    )

    permuted = (signs * differences).mean(axis=1)

    p_value = (
        np.sum(np.abs(permuted) >= abs(observed)) + 1
    ) / (n + 1)

    return observed, p_value


def bootstrap_ci(a, b, n=10000, seed=42):
    rng = np.random.default_rng(seed)

    differences = a - b

    indices = rng.integers(
        0,
        len(differences),
        size=(n, len(differences))
    )

    means = differences[indices].mean(axis=1)

    return np.percentile(means, [2.5, 97.5])


if __name__ == "__main__":
    metrics = pd.read_csv(
        "results/per_query_metrics.csv"
    )

    scores = metrics.pivot(
        index="query_id",
        columns="method",
        values="nDCG@10"
    )

    comparisons = [
        ("dense", "bm25"),
        ("bm25_ce_100", "bm25"),
        ("dense_ce_100", "dense"),
        ("hybrid_ce_100", "hybrid_100"),
        ("hybrid_ce_100", "dense"),
        ("hybrid_ce_100", "dense_ce_100"),
        ("hybrid_ce_100", "hybrid_ce_50"),
        ("hybrid_ce_50", "hybrid_ce_20"),
        ("optimized_fp32_ivf_64", "optimized_fp32_flat"),
        ("optimized_int8_ivf_32", "optimized_fp32_flat"),
        ("ivfpq_32", "flat"),
        ("pca_128", "flat")
    ]

    rows = []

    for method, baseline in comparisons:
        paired = scores[[method, baseline]].dropna()

        a = paired[method].to_numpy()
        b = paired[baseline].to_numpy()

        delta, p = paired_test(a, b)
        low, high = bootstrap_ci(a, b)

        rows.append({
            "method": method,
            "baseline": baseline,
            "queries": len(a),
            "delta_ndcg": delta,
            "relative_change_pct": (
                delta / b.mean() * 100
            ),
            "ci_low": low,
            "ci_high": high,
            "p_value": p,
            "wins": int(np.sum(a > b)),
            "ties": int(np.sum(a == b)),
            "losses": int(np.sum(a < b))
        })

    results = pd.DataFrame(rows)

    # Holm correction for multiple comparisons
    p = results["p_value"].to_numpy()
    order = np.argsort(p)

    adjusted = np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )

    corrected = np.empty_like(p)
    corrected[order] = np.minimum(adjusted, 1.0)

    results["p_holm"] = corrected
    results["significant"] = corrected < 0.05

    results.to_csv(
        "results/statistical_tests.csv",
        index=False
    )

    print(results.round(4).to_string(index=False))