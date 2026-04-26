"""Synthetic skill-occupation panel for the cross-sector clusters project.

Schema (long):
    occupation_id, occupation_title, sector, skill, weight

Generates ~150 skills × ~1,500 occupations across 6 sectors with deterministic seed.

Run as a module to materialise the parquet + the pickled networkx graph::

    python -m skill_clusters.data
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
RAW = DATA_DIR / "raw"
PROCESSED = DATA_DIR / "processed"

SECTORS = ["ICT", "Finance", "Healthcare", "Education", "Manufacturing", "Public-Sector"]

# Hand-curated skill vocabulary, grouped by latent theme. Themes are NOT
# the model's clusters — they are a generative prior the model has to recover.
SKILL_THEMES: dict[str, list[str]] = {
    "Programming": [
        "Python", "SQL", "Java", "JavaScript", "TypeScript", "Go", "C#", "C++", "R",
        "Bash", "Git", "Linux", "REST APIs", "GraphQL", "Microservices",
    ],
    "Data": [
        "Pandas", "Spark", "dbt", "Airflow", "Snowflake", "BigQuery", "Power BI",
        "Tableau", "Looker", "Kafka", "Data Modelling", "ETL Design", "Data Quality",
        "MLflow", "Feature Engineering",
    ],
    "Cloud-DevOps": [
        "AWS", "Azure", "GCP", "Terraform", "Kubernetes", "Docker", "CI-CD",
        "Observability", "SRE", "Networking", "IAM", "Cost Optimisation",
        "FinOps", "Disaster Recovery",
    ],
    "Security": [
        "Threat Modelling", "SIEM", "Penetration Testing", "Cryptography",
        "Identity Management", "Zero Trust", "GRC", "PDPL Compliance", "GDPR",
        "Incident Response",
    ],
    "AI-ML": [
        "Scikit-learn", "PyTorch", "Deep Learning", "NLP", "Computer Vision",
        "RAG Systems", "Prompt Engineering", "MLOps", "Model Evaluation",
        "Responsible AI", "Vector Search",
    ],
    "Finance-Quant": [
        "Risk Modelling", "IFRS-9", "Credit Scoring", "Treasury Ops",
        "Anti-Money-Laundering", "Basel-III", "Financial Statements",
        "Actuarial Methods", "Pricing", "Portfolio Optimisation",
    ],
    "Healthcare": [
        "Clinical Workflow", "HL7-FHIR", "Electronic Health Records", "Triage",
        "Patient Safety", "Health Informatics", "Epidemiology",
        "Medical Coding", "Pharmacovigilance", "Telemedicine",
    ],
    "Education": [
        "Curriculum Design", "Assessment Design", "EdTech Tooling",
        "Adult Learning", "Learning Analytics", "Instructional Design",
        "Pedagogy", "Course Authoring",
    ],
    "Manufacturing": [
        "Lean", "Six Sigma", "PLC Programming", "SCADA", "Quality Control",
        "Predictive Maintenance", "Supply Chain", "ERP-SAP", "Industrial IoT",
        "Robotics",
    ],
    "Public-Policy": [
        "Policy Analysis", "Stakeholder Engagement", "Regulatory Drafting",
        "Public Procurement", "Open Data", "Smart-City Strategy",
        "Programme Evaluation",
    ],
    "Soft-skills": [
        "Communication", "Stakeholder Management", "Project Management",
        "Agile Delivery", "Change Management", "Negotiation", "Mentoring",
        "Decision Making", "Conflict Resolution", "Workshop Facilitation",
    ],
}

# Sector affinity per theme: how likely an occupation in `sector` is to draw from `theme`.
SECTOR_THEME_AFFINITY: dict[str, dict[str, float]] = {
    "ICT":           {"Programming": 0.85, "Data": 0.75, "Cloud-DevOps": 0.80, "Security": 0.55, "AI-ML": 0.55, "Soft-skills": 0.55},
    "Finance":       {"Finance-Quant": 0.85, "Data": 0.55, "Programming": 0.40, "Security": 0.45, "Cloud-DevOps": 0.30, "Soft-skills": 0.55, "AI-ML": 0.30},
    "Healthcare":    {"Healthcare": 0.85, "Data": 0.40, "Programming": 0.20, "Security": 0.35, "Soft-skills": 0.55, "AI-ML": 0.25, "Cloud-DevOps": 0.20},
    "Education":     {"Education": 0.85, "Data": 0.30, "Programming": 0.25, "AI-ML": 0.25, "Soft-skills": 0.65, "Cloud-DevOps": 0.20},
    "Manufacturing": {"Manufacturing": 0.85, "Data": 0.40, "Programming": 0.30, "Cloud-DevOps": 0.30, "AI-ML": 0.25, "Soft-skills": 0.50},
    "Public-Sector": {"Public-Policy": 0.80, "Data": 0.45, "Programming": 0.30, "Security": 0.40, "Soft-skills": 0.65, "AI-ML": 0.20, "Cloud-DevOps": 0.25},
}

OCCUPATION_PREFIXES: dict[str, list[str]] = {
    "ICT":           ["Software Engineer", "Data Engineer", "Cloud Architect", "Security Analyst", "ML Engineer", "DevOps Lead", "Site Reliability Engineer"],
    "Finance":       ["Risk Analyst", "Quant Analyst", "Compliance Officer", "Treasury Analyst", "Credit Modeller", "Audit Manager"],
    "Healthcare":    ["Health Informatician", "Clinical Data Lead", "Hospital Operations Manager", "Epidemiologist", "Pharmacovigilance Lead"],
    "Education":     ["Curriculum Designer", "Learning Analytics Lead", "Instructional Designer", "EdTech Product Lead"],
    "Manufacturing": ["Process Engineer", "Quality Engineer", "Supply Chain Analyst", "Maintenance Lead", "Robotics Engineer"],
    "Public-Sector": ["Policy Analyst", "Smart-City Lead", "Programme Manager", "Open-Data Lead", "Procurement Officer"],
}

ALL_SKILLS: list[str] = sorted({s for skills in SKILL_THEMES.values() for s in skills})


def _occupations_per_sector(total: int = 1500) -> dict[str, int]:
    """Distribute total occupations across sectors, ICT slightly larger."""
    weights = {"ICT": 0.30, "Finance": 0.16, "Healthcare": 0.16, "Education": 0.12, "Manufacturing": 0.14, "Public-Sector": 0.12}
    return {s: int(round(total * w)) for s, w in weights.items()}


def build_panel(seed: int = 42, n_occupations: int = 1500) -> pd.DataFrame:
    """Build a long skill-occupation panel.

    Returns a DataFrame with columns:
        occupation_id, occupation_title, sector, skill, weight
    """
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    occ_id = 0

    for sector, n in _occupations_per_sector(n_occupations).items():
        affinity = SECTOR_THEME_AFFINITY[sector]
        prefixes = OCCUPATION_PREFIXES[sector]
        for _ in range(n):
            occ_id += 1
            title = f"{rng.choice(prefixes)} L{rng.integers(1, 6)}"
            # Pick which themes this occupation pulls from
            chosen_themes: list[str] = []
            for theme, p in affinity.items():
                if rng.random() < p:
                    chosen_themes.append(theme)
            # Always sprinkle a small chance of any theme (the cross-sector noise)
            for theme in SKILL_THEMES:
                if theme not in chosen_themes and rng.random() < 0.06:
                    chosen_themes.append(theme)

            chosen_skills: set[str] = set()
            for theme in chosen_themes:
                pool = SKILL_THEMES[theme]
                k = int(rng.integers(2, max(3, min(7, len(pool)))))
                chosen_skills.update(rng.choice(pool, size=k, replace=False).tolist())

            for skill in chosen_skills:
                weight = float(np.clip(rng.normal(0.7, 0.18), 0.1, 1.0))
                rows.append(dict(
                    occupation_id=f"O-{occ_id:05d}",
                    occupation_title=title,
                    sector=sector,
                    skill=skill,
                    weight=weight,
                ))
    df = pd.DataFrame(rows)
    return df


def build_skill_graph(panel: pd.DataFrame, alpha: float = 0.25, prune_threshold: float = 1.5):
    """Build the weighted skill co-occurrence graph from the long panel.

    Edge weight between (s_i, s_j) =
        sum over occupations o of weight_o(s_i) * weight_o(s_j) * (1 + alpha * is_cross_sector_pair)

    A cross-sector boost lifts the weight of pairs that co-occur outside their
    skill's majority sector — keeps the partition from collapsing into one
    cluster per sector.
    """
    import networkx as nx

    # Skill -> majority sector (used to detect cross-sector co-occurrence)
    majority = (
        panel.groupby(["skill", "sector"]).size().reset_index(name="n")
        .sort_values(["skill", "n"], ascending=[True, False])
        .drop_duplicates("skill")
        .set_index("skill")["sector"].to_dict()
    )

    edge_weights: dict[tuple[str, str], float] = {}
    for _, group in panel.groupby("occupation_id"):
        skills = group["skill"].tolist()
        weights = group["weight"].tolist()
        sectors = group["sector"].iloc[0]
        for i in range(len(skills)):
            for j in range(i + 1, len(skills)):
                a, b = sorted([skills[i], skills[j]])
                base = weights[i] * weights[j]
                cross = (majority.get(a) != sectors) or (majority.get(b) != sectors)
                w = base * (1.0 + alpha * (1.0 if cross else 0.0))
                edge_weights[(a, b)] = edge_weights.get((a, b), 0.0) + w

    G = nx.Graph()
    G.add_nodes_from(panel["skill"].unique().tolist())
    for (a, b), w in edge_weights.items():
        if w >= prune_threshold:
            G.add_edge(a, b, weight=w)

    # Drop singleton components — keep the giant component
    if G.number_of_edges() > 0:
        components = sorted(nx.connected_components(G), key=len, reverse=True)
        keep = components[0]
        G = G.subgraph(keep).copy()
    return G


def make_training_artifacts() -> tuple[pd.DataFrame, "object"]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    panel_path = PROCESSED / "skills_occupations.parquet"
    panel.to_parquet(panel_path, index=False)

    G = build_skill_graph(panel)
    graph_path = PROCESSED / "skill_graph.gpickle"
    with open(graph_path, "wb") as f:
        pickle.dump(G, f)

    return panel, G


if __name__ == "__main__":
    panel, G = make_training_artifacts()
    print(f"wrote {len(panel):,} (occupation x skill) rows -> data/processed/skills_occupations.parquet")
    print(f"wrote skill graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> data/processed/skill_graph.gpickle")
