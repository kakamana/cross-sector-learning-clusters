"use client";

import { useEffect, useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type Cluster = {
  cluster_id: number;
  size: number;
  top_skills: string[];
  sector_mix: Record<string, number>;
  dominant_sectors: string[];
};

const SECTOR_COLORS: Record<string, string> = {
  ICT: "bg-blue-500",
  Finance: "bg-emerald-500",
  Healthcare: "bg-rose-500",
  Education: "bg-amber-500",
  Manufacturing: "bg-slate-500",
  "Public-Sector": "bg-violet-500",
};

export default function Home() {
  const [clusters, setClusters] = useState<Cluster[] | null>(null);
  const [loading, setLoading] = useState(false);

  async function load() {
    setLoading(true);
    try {
      const res = await fetch(`${API}/clusters`);
      setClusters(await res.json());
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    load();
  }, []);

  return (
    <main className="min-h-screen p-8 max-w-5xl mx-auto">
      <h1 className="text-3xl font-bold">Cross-Sector Learning Clusters</h1>
      <p className="opacity-70 mb-6">
        Louvain communities over a skill co-occurrence graph — anchored in ICT,
        bleeding across sectors where skills travel.
      </p>

      <button
        onClick={load}
        disabled={loading}
        className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Loading..." : "Refresh clusters"}
      </button>

      {clusters && (
        <div className="mt-8 grid grid-cols-1 gap-4">
          {clusters.map((c) => (
            <div key={c.cluster_id} className="rounded-2xl border p-4">
              <div className="flex items-center justify-between">
                <div className="text-xs uppercase tracking-wide opacity-60">
                  Cluster #{c.cluster_id} - {c.size} skills
                </div>
                <div className="text-xs opacity-60">
                  Dominant: {c.dominant_sectors.join(" - ")}
                </div>
              </div>
              <div className="mt-2 flex flex-wrap gap-2">
                {c.top_skills.map((s) => (
                  <span
                    key={s}
                    className="text-sm rounded-full border px-3 py-1"
                  >
                    {s}
                  </span>
                ))}
              </div>
              <div className="mt-3">
                <div className="text-xs opacity-60 mb-1">Sector mix</div>
                <div className="flex h-3 rounded-full overflow-hidden">
                  {Object.entries(c.sector_mix)
                    .sort((a, b) => b[1] - a[1])
                    .map(([sector, share]) => (
                      <div
                        key={sector}
                        title={`${sector}: ${(share * 100).toFixed(1)}%`}
                        className={`${SECTOR_COLORS[sector] ?? "bg-zinc-400"}`}
                        style={{ width: `${share * 100}%` }}
                      />
                    ))}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </main>
  );
}
