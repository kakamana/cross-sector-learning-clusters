"""Louvain community detection + random-walk skill embeddings.

`python -m skill_clusters.models` will train both, persist to ``models/``.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
DATA_PROC = Path(__file__).resolve().parents[2] / "data" / "processed"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def run_louvain(G, seed: int = 42) -> tuple[dict[str, int], float]:
    """Greedy Louvain modularity-maximisation. Returns (partition, modularity Q)."""
    import community as community_louvain  # python-louvain

    partition = community_louvain.best_partition(G, weight="weight", random_state=seed)
    Q = community_louvain.modularity(partition, G, weight="weight")
    return partition, float(Q)


def random_walk_embeddings(
    G,
    dim: int = 64,
    walks_per_node: int = 10,
    walk_length: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """Random-walk embeddings via TruncatedSVD on the walk co-occurrence matrix.

    Substitute for full Node2Vec when gensim isn't available — same shape of
    output, same downstream usage. The walk distribution is biased by edge weights.
    """
    from sklearn.decomposition import TruncatedSVD

    rng = np.random.default_rng(seed)
    nodes = sorted(G.nodes())
    idx_of = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)

    co = np.zeros((n, n), dtype=np.float32)

    neighbours_cache: dict[str, tuple[list[str], np.ndarray]] = {}
    for v in nodes:
        nbrs = list(G.neighbors(v))
        if not nbrs:
            neighbours_cache[v] = ([], np.array([]))
            continue
        weights = np.array([G[v][u].get("weight", 1.0) for u in nbrs], dtype=np.float64)
        weights = weights / weights.sum()
        neighbours_cache[v] = (nbrs, weights)

    window = 5
    for start in nodes:
        for _ in range(walks_per_node):
            walk = [start]
            cur = start
            for _step in range(walk_length - 1):
                nbrs, w = neighbours_cache[cur]
                if not nbrs:
                    break
                cur = str(rng.choice(nbrs, p=w))
                walk.append(cur)
            for i, a in enumerate(walk):
                lo = max(0, i - window)
                hi = min(len(walk), i + window + 1)
                for j in range(lo, hi):
                    if i == j:
                        continue
                    co[idx_of[a], idx_of[walk[j]]] += 1.0

    # Symmetric, then SVD
    co = (co + co.T) / 2.0
    # log-shifted PMI-ish smoothing for stability
    smoothed = np.log1p(co)
    k = min(dim, max(2, n - 1))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    emb = svd.fit_transform(smoothed)
    return emb.astype(np.float32), nodes


def stability_ari(G, n_runs: int = 5) -> float:
    """Adjusted Rand Index across n_runs of Louvain (different seeds)."""
    from itertools import combinations

    from sklearn.metrics import adjusted_rand_score

    partitions = []
    nodes = sorted(G.nodes())
    for s in range(n_runs):
        p, _ = run_louvain(G, seed=s)
        partitions.append([p[n] for n in nodes])
    aris = [adjusted_rand_score(a, b) for a, b in combinations(partitions, 2)]
    return float(np.mean(aris)) if aris else 0.0


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def main():
    panel = pd.read_parquet(DATA_PROC / "skills_occupations.parquet")
    with open(DATA_PROC / "skill_graph.gpickle", "rb") as f:
        G = pickle.load(f)

    partition, Q = run_louvain(G)
    save(partition, "communities.joblib")
    print(f"Louvain: {len(set(partition.values()))} communities, modularity Q = {Q:.3f}")

    emb, names = random_walk_embeddings(G, dim=64, walks_per_node=8, walk_length=15)
    save((emb, names), "skill_embeddings.joblib")
    print(f"Embeddings: shape {emb.shape} for {len(names)} skills")

    ari = stability_ari(G, n_runs=3)
    print(f"Stability (ARI across 3 seeds): {ari:.3f}")

    return partition, Q, emb


if __name__ == "__main__":
    main()
