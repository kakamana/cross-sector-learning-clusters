# Notebook 03 — Louvain + Random-walk embeddings

## 1. Louvain
>>> `from skill_clusters.models import run_louvain; partition, Q = run_louvain(G)`
>>> Print Q, # communities, top-10 skills per community.

## 2. Stability
>>> Repeat 5 seeds, report ARI matrix and median-Q partition.

## 3. Embeddings
>>> `embeddings, names = random_walk_embeddings(G, dim=64, walks=10, length=20)`
>>> Mean intra-cluster cosine vs random-cluster baseline.

## 4. Persist
>>> `models.save(partition, "communities.joblib")`
>>> `models.save((embeddings, names), "skill_embeddings.joblib")`
