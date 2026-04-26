# Notebook 02 — Graph construction & features

>>> `from skill_clusters.features import build_graph`

## 1. Co-occurrence weights
- Raw co-occurrence + cross-sector boost α
- Histogram of edge weights; pick prune threshold τ

## 2. Graph properties
- # nodes, # edges, density
- Degree distribution (log-log)
- Connected components — should be ~1 giant component after pruning

## 3. Persistence
>>> `nx.write_gpickle(G, "data/processed/skill_graph.gpickle")`
