# Notebook 01 — EDA: Skill-Occupation Matrix

>>> `from skill_clusters.data import build_panel; df = build_panel()`

## 1. Shape & sparsity
- N skills, N occupations, % non-zero cells
- Top-30 skills by occupation-frequency
- Long-tail distribution (skills appearing in <5 occupations)

## 2. Sector mix
- Occupations per sector
- Mean skills per occupation by sector
- ICT vs non-ICT skill-frequency comparison

## 3. Co-occurrence pre-screen
- Heatmap of top-30 × top-30 skills
- Anchor: where does Python sit? SQL? Communication?

## 4. Hypotheses
1. Python + SQL form a backbone present in every sector.
2. Cloud / DevOps cluster is ICT-anchored but bleeds into Finance + Public.
3. Communication skills are pan-sector and form a distinct cluster.
