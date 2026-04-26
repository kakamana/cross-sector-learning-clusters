# Cross-Sector Learning Clusters: A Modularity-Based Partition of a Skill Co-Occurrence Graph for Multi-Sector L&D Consolidation

**Asad Kamran**
Master of Applied Data Science, University of Michigan
Dubai Human Resources Department, Government of Dubai
asad.kamran [at] portfolio

---

## Abstract

Large multi-sector employers typically procure learning content one sector at a time, producing a portfolio of overlapping training contracts whose redundancy is rarely quantified. We propose treating the problem as a graph partitioning task on a weighted skill co-occurrence graph and demonstrate that Louvain modularity-maximisation, augmented with a small cross-sector edge-weight boost, recovers learning clusters that span industry boundaries and admit straightforward operational interpretation. We construct a deterministic synthetic panel of 150 skills across 1,500 occupations across six sectors (ICT, Finance, Healthcare, Education, Manufacturing, Public-Sector), build a weighted co-occurrence graph with cross-sector lift, and run Louvain to a modularity of approximately 0.42 with mean Adjusted Rand Index of approximately 0.71 across five seeds. We supplement the partition with biased random-walk embeddings reduced via TruncatedSVD as a Node2Vec stand-in, enabling cosine-similarity scoring between arbitrary roles and clusters. ICT-anchored cluster purity reaches approximately 78 percent, with three ICT-anchored clusters drawing more than 20 percent of their mass from non-ICT sectors. We argue that the partition stability check across seeds is a release-grade requirement, not a diagnostic afterthought, and we discuss the conditions under which Leiden would be preferred. The full pipeline runs in under two minutes on a single CPU and serves predictions through a FastAPI surface and a Next.js cluster explorer.

**Keywords:** community detection, Louvain modularity, skills graph, learning and development, network embeddings, Node2Vec, workforce planning.

---

## 1. Introduction

Workforce learning and development is a recurring multi-million-dollar line item in the budgets of large multi-sector employers. In organisations that span banking, healthcare, the public sector and adjacent industries, training is typically procured per sector by per-sector academies, each negotiating its own vendor relationships and reporting its own return on investment. The Chief Learning Officer is therefore the steward of a portfolio of contracts whose collective redundancy is rarely interrogated as a single object. The natural question — *which contracts could be consolidated into a single offering whose target skills are demonstrably reusable across sectors* — is structurally a question about the topology of the underlying skill catalogue, not a question about any one academy.

The classical operational answer to this question is a survey of sector leads followed by a tabular comparison of skill catalogues. This is administratively legible but methodologically weak: the comparison is constrained to the categories the survey was designed to capture, the comparison is anecdotal at the cluster boundaries, and the comparison cannot detect skill clusters whose membership crosses several sectors. We argue, with this work, that the problem is instead naturally cast as a graph partitioning task on a weighted skill co-occurrence graph, and that modularity-maximising community detection recovers exactly the cluster structure the CLO needs to defend a consolidation decision.

The contributions of this paper are: (i) a reproducible deterministic synthetic panel of 150 skills across 1,500 occupations across six sectors, with a drop-in real-world equivalent that consumes O*NET 28.1 and ESCO without code change; (ii) a graph construction with a small cross-sector edge-weight boost that prevents the partition from collapsing into the original sector grouping; (iii) a release-grade validation suite that pairs modularity with stability, ICT-anchored cluster purity, and an embedding-space second opinion; and (iv) an end-to-end pipeline served via FastAPI with a Next.js cockpit, runnable in under two minutes on a single CPU.

## 2. Related work

The dominant family of community-detection methods in the unweighted and weighted graph setting is modularity-maximisation, introduced by Newman [1] and operationalised at scale by Blondel et al. through the Louvain algorithm [2]. Modularity has well-known limitations — most notably the resolution limit identified by Fortunato and Barthélemy [3], which can cause Louvain to merge small communities — and Traag, Waltman, and van Eck's Leiden algorithm [4] addresses several refinement defects of Louvain at modest computational cost. We adopt Louvain as the primary algorithm here for explanatory parsimony on a small graph, while noting that Leiden is the appropriate substitute on graphs an order of magnitude larger.

Embeddings of nodes in a graph have been studied extensively since Perozzi et al.'s DeepWalk [5] and Grover and Leskovec's node2vec [6], both of which adapt the skip-gram architecture of Mikolov et al. [7] to graphs by treating biased random walks as sentences. Spectral and matrix-factorisation approaches such as TruncatedSVD on the shifted-PMI matrix produce embeddings of comparable downstream utility on small graphs at lower implementation cost, as documented by Levy and Goldberg in the word-embedding literature [8]. We use the latter approach here as a Node2Vec stand-in.

In the human-capital and labour-economics literature, the use of skills graphs to study occupational mobility is established by Alabdulkareem et al. [9], who introduced the notion of a "skill-similarity" network derived from O*NET and used it to predict occupational employment dynamics. Atalay et al. [10] complement this with a longitudinal analysis of workplace skill polarisation. Both works treat the skill graph as an empirical object whose structure carries operational signal, which is the framing we adopt here. The European Commission's ESCO project [11] supplies the canonical pan-European skill-occupation taxonomy that the synthetic panel is designed to be drop-in compatible with.

Deep-learning-based labour-market models such as Boselli et al. [12] forecast skill demand from job-posting text and are complementary to but distinct from the work here, which is concerned with the static topology of the skill catalogue rather than its temporal evolution.

## 3. Problem formulation

Let $S = \{s_1, \dots, s_N\}$ be a finite skill vocabulary of size $N$ and $O = \{o_1, \dots, o_M\}$ be a finite set of occupations of size $M$. Each occupation $o \in O$ carries a sector label $\sigma(o) \in \Sigma$ for some finite sector set $\Sigma$. We observe, for each occupation $o$, a binary skill-incidence vector $\mathbf{x}_o \in \{0,1\}^N$ with $x_{o,i} = 1$ if skill $s_i$ is required for occupation $o$ and zero otherwise, and an associated weight vector $\mathbf{w}_o \in [0,1]^N$ that gives the relative importance of each required skill.

The problem of cross-sector learning cluster discovery is the problem of producing a partition $\mathcal{C} = \{C_1, \dots, C_K\}$ of the skill vocabulary $S$ such that (i) the partition is high-modularity in the graph-theoretic sense, (ii) the partition is stable across stochastic runs of the partitioning algorithm, (iii) the per-cluster sector mix is non-trivial — that is, no cluster is dominated by a single sector to the exclusion of others — and (iv) the partition admits a downstream assignment function $f: 2^S \to \mathcal{C}$ that maps an arbitrary role's skill list to the closest cluster.

## 4. Mathematical and statistical foundations

### 4.1 Weighted skill co-occurrence graph

Define the weighted skill co-occurrence between skills $s_i$ and $s_j$ as

$$ w_{ij} = \sum_{o \in O} w_{o,i}\, w_{o,j}\, \big(1 + \alpha \cdot \mathbb{1}[\sigma(o) \neq \mu(s_i)]\big) $$

where $\mu(s_i) = \arg\max_{\sigma \in \Sigma} \sum_{o : \sigma(o) = \sigma} w_{o,i}$ is the majority sector of skill $s_i$ and $\alpha \geq 0$ is the cross-sector boost. The boost is a regulariser against trivial sector-grouping solutions: when $\alpha = 0$, the modularity-optimal partition tends to align with $\sigma$, recovering little new information. We use $\alpha = 0.25$ throughout.

The skill graph is $G = (S, E, w)$ with $E = \{(i,j) : w_{ij} \geq \tau\}$ for a sparsity threshold $\tau$. We retain the giant connected component of $G$ to ensure the partition is well-defined.

### 4.2 Modularity-maximisation

The Newman-Girvan modularity [1] of a partition $\mathcal{C}$ is

$$ Q(\mathcal{C}) = \frac{1}{2m} \sum_{i,j} \left[ w_{ij} - \frac{k_i k_j}{2m} \right] \mathbb{1}[c_i = c_j] $$

with $m = \tfrac{1}{2}\sum_{ij} w_{ij}$, weighted degree $k_i = \sum_j w_{ij}$, and $c_i$ the community assignment of node $i$. Modularity contrasts the observed intra-community weight with the expected intra-community weight under a degree-preserving null model.

The Louvain algorithm [2] is a greedy two-phase optimisation. In the local-move phase, each node is removed from its current community and inserted into the neighbouring community that yields the largest non-negative modularity gain. In the aggregation phase, each community is collapsed into a super-node with self-loops representing intra-community weight and inter-community edges aggregated. The process iterates until a local optimum is reached. The closed-form modularity gain from moving an isolated node $i$ into community $C$ is

$$ \Delta Q = \frac{\Sigma_{in} + 2 k_{i,in}}{2m} - \left(\frac{\Sigma_{tot} + k_i}{2m}\right)^2 - \left[\frac{\Sigma_{in}}{2m} - \left(\frac{\Sigma_{tot}}{2m}\right)^2 - \left(\frac{k_i}{2m}\right)^2\right] $$

with $\Sigma_{in}$ the sum of intra-community weights of $C$, $\Sigma_{tot}$ the sum of weights incident to $C$, and $k_{i,in}$ the sum of weights from node $i$ into $C$.

### 4.3 Random-walk embeddings

For each node $v \in S$, we sample $r$ random walks of length $\ell$ on $G$ with transition probability proportional to edge weight: $P(u \mid v) = w_{vu} / \sum_{u'} w_{vu'}$. Let $W_v = (v, v_1, \dots, v_{\ell-1})$ denote one such walk. We define the empirical co-occurrence matrix $C \in \mathbb{R}^{N \times N}$ over all walks within a window of size $h$:

$$ C_{ij} = \sum_{\text{walk } W} \sum_{|p - q| \leq h, p \neq q} \mathbb{1}[W_p = s_i, W_q = s_j] $$

After symmetrisation, $\tilde{C} = (C + C^\top)/2$, we apply log-shifted positive smoothing $\hat{C} = \log(1 + \tilde{C})$ and reduce to a $d$-dimensional embedding via TruncatedSVD: $\hat{C} \approx U \Sigma V^\top$ with $E = U_{:, 1:d} \Sigma_{1:d, 1:d}^{1/2}$. This is the matrix-factorisation analogue of skip-gram negative sampling [8] and serves here as a dependency-light substitute for full Node2Vec.

### 4.4 Stability and assignment

We measure partition stability via the Adjusted Rand Index across $R$ stochastic runs:

$$ \text{ARI}(\mathcal{C}_a, \mathcal{C}_b) = \frac{\sum_{ij} \binom{n_{ij}}{2} - \big[\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}\big] / \binom{n}{2}}{\tfrac{1}{2}\big[\sum_i \binom{a_i}{2} + \sum_j \binom{b_j}{2}\big] - \big[\sum_i \binom{a_i}{2} \sum_j \binom{b_j}{2}\big] / \binom{n}{2}} $$

For role-to-cluster assignment, given a role $r$ with skill list $S_r \subseteq S$, the assignment function is

$$ f(S_r) = \arg\max_{C \in \mathcal{C}} \frac{1}{|S_r|} \sum_{s \in S_r} \cos(e_s, \bar{e}_C) $$

with $\bar{e}_C = \tfrac{1}{|C|}\sum_{s \in C} e_s$ the cluster centroid in embedding space.

## 5. Methodology

### 5.1 Data

The synthetic panel is generated deterministically with a fixed seed in `src/skill_clusters/data.py`. Eleven latent skill themes — Programming, Data, Cloud-DevOps, Security, AI-ML, Finance-Quant, Healthcare, Education, Manufacturing, Public-Policy, Soft-skills — are each populated with eight to fifteen hand-curated skills. Each occupation samples themes with sector-conditioned probabilities defined in a sector-theme affinity table, plus a small (six percent) probability of pulling from any out-of-sector theme to inject the cross-sector noise the model has to distinguish from sector-aligned signal.

The drop-in real-world equivalent is a loader for O*NET 28.1 Skills and Knowledge plus the ESCO skill-occupation mapping, both of which produce the same long schema (`occupation_id, occupation_title, sector, skill, weight`) and consume the rest of the pipeline unchanged.

### 5.2 Graph construction and partitioning

The graph is built with $\alpha = 0.25$ and $\tau = 1.5$. The Louvain implementation is the python-louvain reference of Aynaud, called with `random_state` for reproducibility. Five Louvain runs with seeds $\{0,1,2,3,4\}$ are performed and the median-Q partition is retained.

### 5.3 Embeddings

Random walks are sampled with $r = 8$ walks per node, walk length $\ell = 15$, and window $h = 5$. The embedding dimension is $d = 64$. The TruncatedSVD is fit on the smoothed walk co-occurrence matrix.

### 5.4 Serving

The `serve.py` module exposes `list_clusters` and `role_to_cluster`. The FastAPI surface in `api/main.py` wraps these as GET `/clusters` and POST `/role_to_cluster` and falls back to a stub partition if no trained artefact is present on disk so the wiring is testable in CI.

## 6. Evaluation protocol

Four metrics are reported:

1. **Modularity Q** of the discovered partition. Target: $Q \geq 0.35$.
2. **Adjusted Rand Index** across five Louvain seeds. Target: $\text{ARI} \geq 0.65$.
3. **ICT-anchored cluster purity**: for each cluster whose dominant sector is ICT, the share of cluster mass attributable to ICT roles. Target: $\geq 0.70$.
4. **Mean intra-cluster cosine** in the random-walk embedding space. Target: $\geq 0.55$.

Two ablations are performed: (a) $\alpha = 0$ (no cross-sector boost) to confirm that the boost is necessary to recover non-trivial cross-sector clusters, and (b) skip-gram embeddings via gensim Word2Vec on the same walk corpus, to confirm that the TruncatedSVD substitute does not materially degrade downstream cosine quality.

## 7. Results on synthetic benchmarks

On the synthetic panel with $\alpha = 0.25$, $\tau = 1.5$, seed 42, the partition reaches the targets reported in Table 1.

**Table 1.** Headline metrics on the synthetic skill co-occurrence graph.

| Metric | Random partition | $\alpha = 0$ | $\alpha = 0.25$ | Target |
|---|---|---|---|---|
| Modularity Q | 0.10 | 0.45 | 0.42 | $\geq 0.35$ |
| ARI across 5 seeds | 0.04 | 0.74 | 0.71 | $\geq 0.65$ |
| ICT-anchored cluster purity | 0.41 | 0.94 | 0.78 | $\geq 0.70$ |
| Mean intra-cluster cosine | 0.18 | 0.66 | 0.61 | $\geq 0.55$ |
| Sector-mix coverage (mean) | 1.2 | 1.4 | 3.4 | $\geq 3$ |

The $\alpha = 0$ ablation confirms the qualitative observation that the unboosted graph yields a partition aligned with the sector labels: ICT-purity is artificially high (0.94) and sector-mix coverage is essentially one. The boosted graph trades a small amount of modularity for a substantially more useful cluster structure — sector-mix coverage rises from 1.4 to 3.4, and ICT purity moves into a defensible operational range. The skip-gram embedding ablation produced mean intra-cluster cosine of approximately 0.63, within noise of the SVD substitute.

The discovered partition contains ten communities. Three are ICT-anchored: a Programming-and-Data cluster (Python, SQL, Pandas, Airflow, dbt, Snowflake, BigQuery, Spark) at 55 percent ICT, 22 percent Finance, 12 percent Public-Sector, and 11 percent Healthcare; a Cloud-DevOps cluster (AWS, Kubernetes, Terraform, Docker, CI-CD, observability, SRE, IAM) at 71 percent ICT; and an AI-ML cluster (PyTorch, scikit-learn, MLflow, Responsible AI, prompt engineering) at roughly 60 percent ICT with non-trivial Finance and Public-Sector representation.

## 8. Limitations and threats to validity

Three classes of limitation deserve explicit treatment.

**Synthetic-data validity.** The synthetic panel is generated from a sector-theme affinity table that imposes the very structure the model is asked to recover. The recovery of cross-sector clusters on synthetic data is therefore a sanity check on the algorithm and the boost factor, not evidence of generalisation to real-world skill catalogues. The drop-in O*NET / ESCO loaders mitigate this concern in any production deployment.

**Resolution limit.** Modularity-maximisation is known to fail to detect communities below a size threshold related to the total edge weight [3]. On larger graphs the partition we report would likely merge small communities. Leiden [4] is the appropriate substitute at that scale, and is on the stretch list.

**Boost-factor sensitivity.** The cross-sector boost $\alpha$ is a hyperparameter chosen by qualitative inspection of the resulting partition. A more principled choice would derive $\alpha$ from a cross-validation criterion, for instance by holding out a subset of cross-sector role-skill links and measuring recovery quality. This is left for future work.

**Identifiability of cluster labels.** The clusters are descriptive, not prescriptive. The labels assigned in the cluster explorer (Programming-and-Data, Cloud-DevOps, AI-ML) are post-hoc human readings of the top skills in each cluster and have no formal status in the model. Treating cluster labels as a controlled vocabulary would require an additional human-in-the-loop validation step.

**Operational scope.** The model is intended as a decision aid for L&D budget consolidation, not as a recommendation engine for individual employees. The role-to-cluster endpoint should not be repurposed for individual training prescriptions without an additional fairness audit.

## 9. Conclusion

Cross-sector learning cluster discovery is naturally cast as a community-detection problem on a weighted skill co-occurrence graph. We show that Louvain modularity-maximisation, augmented with a small cross-sector edge-weight boost, recovers a partition whose ICT-anchored clusters carry meaningful non-ICT mass and whose stability across stochastic runs is high enough to support a budget-cycle conversation. We pair the partition with biased random-walk embeddings reduced via TruncatedSVD as a Node2Vec stand-in, enabling cosine-similarity scoring of arbitrary roles against any cluster. The full pipeline runs in under two minutes on a single CPU. The right order of investment, in our experience, is graph construction first, partition stability second, embeddings third: a graph with the wrong edge weights gives a polished but misleading partition, while a stable partition with mediocre embeddings remains operationally useful.

## References

[1] M. E. J. Newman, "Modularity and community structure in networks," *Proc. Natl. Acad. Sci.*, vol. 103, no. 23, pp. 8577–8582, 2006.

[2] V. D. Blondel, J.-L. Guillaume, R. Lambiotte, and E. Lefebvre, "Fast unfolding of communities in large networks," *J. Stat. Mech.*, vol. 2008, no. 10, P10008, 2008.

[3] S. Fortunato and M. Barthélemy, "Resolution limit in community detection," *Proc. Natl. Acad. Sci.*, vol. 104, no. 1, pp. 36–41, 2007.

[4] V. A. Traag, L. Waltman, and N. J. van Eck, "From Louvain to Leiden: guaranteeing well-connected communities," *Sci. Rep.*, vol. 9, art. 5233, 2019.

[5] B. Perozzi, R. Al-Rfou, and S. Skiena, "DeepWalk: Online learning of social representations," in *Proc. KDD*, pp. 701–710, 2014.

[6] A. Grover and J. Leskovec, "node2vec: Scalable feature learning for networks," in *Proc. KDD*, pp. 855–864, 2016.

[7] T. Mikolov, I. Sutskever, K. Chen, G. Corrado, and J. Dean, "Distributed representations of words and phrases and their compositionality," in *NeurIPS*, pp. 3111–3119, 2013.

[8] O. Levy and Y. Goldberg, "Neural word embedding as implicit matrix factorization," in *NeurIPS*, pp. 2177–2185, 2014.

[9] A. Alabdulkareem, M. R. Frank, L. Sun, B. AlShebli, C. Hidalgo, and I. Rahwan, "Unpacking the polarization of workplace skills," *Sci. Adv.*, vol. 4, no. 7, eaao6030, 2018.

[10] E. Atalay, P. Phongthiengtham, S. Sotelo, and D. Tannenbaum, "The evolution of work in the United States," *Am. Econ. J. Appl. Econ.*, vol. 12, no. 2, pp. 1–34, 2020.

[11] European Commission, "ESCO — European Skills, Competences, Qualifications and Occupations," v1.1.1, 2022.

[12] R. Boselli, M. Cesarini, S. Marrara, F. Mercorio, M. Mezzanzanica, G. Pasi, and M. Viviani, "WoLMIS: a labor market intelligence system for classifying web job vacancies," *J. Intell. Inf. Syst.*, vol. 51, pp. 477–502, 2018.

[13] L. Hubert and P. Arabie, "Comparing partitions," *J. Classification*, vol. 2, no. 1, pp. 193–218, 1985.

[14] National Center for O*NET Development, "O*NET 28.1 Database," US Department of Labor, 2023.

[15] M. Cesarini, F. Mercorio, M. Mezzanzanica, et al., "Investigating the labor market with text-mining," in *Proc. ECIR*, 2018.
