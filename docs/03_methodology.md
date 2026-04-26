# Methodology — Cross-Sector Learning Clusters

Two passes, one graph:
1. **Communities** — Louvain modularity-maximisation on the weighted skill co-occurrence graph.
2. **Embeddings** — random-walk (Node2Vec-style) skill embeddings for downstream similarity queries.

---

## 1. Graph construction
Let $S = \{s_1, \dots, s_{150}\}$ be the skill vocabulary and $O = \{o_1, \dots, o_{1500}\}$ the occupations, each occupation tagged with a sector $\sigma(o) \in \{\text{ICT, Finance, Healthcare, Education, Manufacturing, Public}\}$.

For each occupation $o$ we observe a binary skill-incidence vector $\mathbf{x}_o \in \{0,1\}^{|S|}$. The **weighted co-occurrence** between skills $s_i, s_j$ is

$$ w_{ij} = \sum_{o \in O} x_{o,i}\, x_{o,j}\, \big(1 + \alpha \cdot \mathbb{1}[\sigma(o) \neq \text{majority}(s_i)]\big) $$

The boost $\alpha$ slightly upweights cross-sector co-occurrences, so the final partition is not a trivial sector grouping.

We construct a graph $G = (S, E, w)$ with edge weight $w_{ij}$ and **prune** edges with $w_{ij} < \tau$ to keep the graph sparse.

## 2. Louvain community detection

Newman-Girvan modularity for a partition $\mathcal{C} = \{C_1, \dots, C_K\}$:

$$ Q = \frac{1}{2m} \sum_{i,j} \left[ w_{ij} - \frac{k_i k_j}{2m} \right] \mathbb{1}[c_i = c_j] $$

where $m = \tfrac{1}{2}\sum_{ij} w_{ij}$, $k_i = \sum_j w_{ij}$ is the (weighted) degree, and $c_i$ is the community assignment of node $i$.

**Louvain** is a greedy two-phase algorithm:
1. **Local move** — for each node $i$, evaluate the modularity gain from moving $i$ into each of its neighbours' communities; pick the move with the largest non-negative $\Delta Q$.
2. **Aggregation** — collapse each community into a super-node, edge weights become sums of inter-community weights.
Iterate until no further improvement.

The modularity gain from moving an isolated node $i$ into community $C$ is

$$ \Delta Q = \left[\frac{\Sigma_{in} + 2 k_{i,in}}{2m} - \left(\frac{\Sigma_{tot} + k_i}{2m}\right)^2\right] - \left[\frac{\Sigma_{in}}{2m} - \left(\frac{\Sigma_{tot}}{2m}\right)^2 - \left(\frac{k_i}{2m}\right)^2\right] $$

with $\Sigma_{in}$ = sum of intra-community weights of $C$, $\Sigma_{tot}$ = sum of weights incident to $C$, $k_{i,in}$ = sum of weights from $i$ into $C$.

**Stability**: we run Louvain with 5 random seeds and report the median-Q partition + ARI across runs.

## 3. Random-walk skill embeddings (Node2Vec-style)

For each skill $s$ we sample $r$ random walks of length $\ell$ over $G$, weighted by the edge weights. The walks form a "sentence corpus"; we then fit a skip-gram (or, in the demo, **TruncatedSVD on the random-walk co-occurrence matrix** as a dependency-light fallback).

Embeddings $\mathbf{e}_s \in \mathbb{R}^d$ with $d=64$ allow us to:
- compute skill-skill cosine similarity,
- score "how close is role $r$ to cluster $C$?" by averaging member-skill embeddings.

## 4. Cluster validation
- **Modularity Q** target >= 0.35
- **ARI across 5 seeds** target >= 0.65
- **ICT-anchored cluster purity** target >= 70%
- **Mean intra-cluster cosine** of the embeddings target >= 0.55

## 5. References
- Blondel et al., *Fast unfolding of communities in large networks*, 2008.
- Newman, *Modularity and community structure in networks*, 2006.
- Grover & Leskovec, *node2vec: Scalable Feature Learning for Networks*, 2016.
- Mikolov et al., *Distributed Representations of Words and Phrases* (skip-gram), 2013.
