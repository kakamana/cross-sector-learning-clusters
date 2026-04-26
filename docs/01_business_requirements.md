# Business Requirements — Cross-Sector Learning Clusters

## 1. Problem Statement
L&D budgets are usually planned **per sector silo** (banking trains for banking, telco trains for telco). Yet many high-impact skills — Python, SQL, cloud architecture, data storytelling — travel across sectors. Leadership wants a data-driven view of **transferable learning clusters** that identifies which skills cluster together across sectors, and which sectors are adjacent to ICT in skill space, so that a single training investment can serve multiple workforce segments.

## 2. Stakeholders
| Role | Interest | Success criterion |
|---|---|---|
| Chief Learning Officer | Cross-sector training ROI | One training program reusable across >= 3 sectors |
| Workforce Planning | Internal-mobility paths | Adjacency map of clusters to roles |
| L&D Vendor Management | Negotiate volume on shared clusters | Top-10 clusters with sector mix |
| Sector COE leads | Defend or expand budget | Per-sector skill-cluster footprint |

## 3. Business Objectives
1. Detect **>= 8 distinct learning clusters** with modularity Q >= 0.35.
2. At least **3 clusters anchored in ICT** that also appear in non-ICT sectors at >= 20% weight.
3. Provide a **"role -> cluster" lookup** so HR can map any role's skill set to its closest cluster.

## 4. KPIs
| KPI | Definition | Target |
|---|---|---|
| Modularity Q | Newman-Girvan modularity of the partition | >= 0.35 |
| ICT-cluster purity | % of in-ICT skills inside an ICT-anchored cluster | >= 70% |
| Sector-mix coverage | mean # of sectors per cluster (>= 5% mass) | >= 3 |
| Cluster stability | ARI across 5 random seeds | >= 0.65 |

## 5. Scope
**In scope:** ~150 skills, ~1,500 occupations, 6 sectors (ICT, Finance, Healthcare, Education, Manufacturing, Public-Sector).
**Out of scope:** firm-specific competency frameworks; live LMS data.

## 6. Constraints
- CPU-only, < 2 minutes to recompute the graph + partition.
- Reproducible: deterministic seed for synthetic data + Louvain.
- Outputs serialised to disk (parquet + pickled graph).

## 7. Risks
| Risk | Mitigation |
|---|---|
| Louvain instability across runs | Report ARI across seeds; pick partition with median Q |
| Trivial clusters (one per sector) | Cap edge weight by inter-sector co-occurrence boost |
| Skill name ambiguity | Curated controlled vocabulary in `data/data_card.md` |
