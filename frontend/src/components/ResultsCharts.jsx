import React from "react";

function LineChart({ title, series, xLabels, yFormatter = (v) => v.toFixed(2) }) {
  const width = 460;
  const height = 190;
  const padL = 50;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const validSeries = series.map((s) => ({
    ...s,
    points: s.values
      .map((v, idx) => (v !== null && v !== undefined ? { idx, v } : null))
      .filter(Boolean),
  }));
  const allVals = validSeries.flatMap((s) => s.points.map((p) => p.v));
  if (allVals.length === 0) return null;

  let minY = Math.min(...allVals);
  let maxY = Math.max(...allVals);
  if (Math.abs(maxY - minY) < 1e-6) {
    minY -= 0.25;
    maxY += 0.25;
  }

  const len = xLabels.length;
  const xPos = (idx) => (len <= 1 ? padL + innerW / 2 : padL + (idx / (len - 1)) * innerW);
  const yPos = (val) => padT + innerH - ((val - minY) / (maxY - minY)) * innerH;

  return (
    <div className="glass-card p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <span className="text-xs font-bold text-slate-100">{title}</span>
        <div className="flex gap-3 text-[11px] font-medium">
          {series.map((s) => (
            <span key={s.name} style={{ color: s.color }}>
              ● {s.name}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
        {[0, 0.5, 1].map((frac) => {
          const y = padT + innerH * (1 - frac);
          const val = minY + (maxY - minY) * frac;
          return (
            <g key={frac}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#1e293b" strokeWidth="1" />
              <text x={padL - 6} y={y + 4} textAnchor="end" fontSize="10" fill="#94a3b8">
                {yFormatter(val)}
              </text>
            </g>
          );
        })}

        {validSeries.map((s) => {
          const pts = s.points.map((p) => `${xPos(p.idx)},${yPos(p.v)}`).join(" ");
          return (
            <g key={s.name}>
              <polyline fill="none" stroke={s.color} strokeWidth="2.4" points={pts} />
              {s.points.map((p) => (
                <circle key={p.idx} cx={xPos(p.idx)} cy={yPos(p.v)} r="3.4" fill={s.color} />
              ))}
            </g>
          );
        })}

        {xLabels.map((lbl, idx) => (
          <text
            key={idx}
            x={xPos(idx)}
            y={height - 8}
            textAnchor="middle"
            fontSize="10"
            fill="#94a3b8"
          >
            {lbl}
          </text>
        ))}
      </svg>
    </div>
  );
}

function EnergyHistogram({ items }) {
  const energies = (items || [])
    .map((d) => d.energy_per_atom)
    .filter((v) => v !== null && v !== undefined && Number.isFinite(v));

  if (energies.length === 0) return null;

  const width = 460;
  const height = 190;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 30;
  const innerW = width - padL - padR;
  const innerH = height - padT - padB;

  const minE = Math.min(...energies);
  const maxE = Math.max(...energies);
  const binsCount = Math.min(8, Math.max(4, energies.length));
  const span = Math.max(1e-3, maxE - minE);
  const binSize = span / binsCount;
  const bins = Array.from({ length: binsCount }, (_, i) => ({
    low: minE + i * binSize,
    high: minE + (i + 1) * binSize,
    count: 0,
  }));

  energies.forEach((e) => {
    const idx = Math.min(binsCount - 1, Math.floor((e - minE) / binSize));
    bins[idx].count += 1;
  });

  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const barW = innerW / binsCount - 6;

  return (
    <div className="glass-card p-4">
      <div className="flex items-center justify-between mb-2">
        <span className="text-xs font-bold text-slate-100">
          CHGNet Energy Distribution ({energies.length} Structures)
        </span>
        <span className="text-[11px] text-violet-300">eV / atom</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
        {bins.map((b, i) => {
          const x = padL + i * (innerW / binsCount) + 3;
          const h = (b.count / maxCount) * innerH;
          const y = padT + innerH - h;
          return (
            <g key={i}>
              <rect
                x={x}
                y={y}
                width={Math.max(8, barW)}
                height={h}
                rx="3"
                fill="url(#energyGrad)"
              />
              <text
                x={x + Math.max(8, barW) / 2}
                y={Math.max(12, y - 4)}
                textAnchor="middle"
                fontSize="10"
                fill="#cbd5e1"
              >
                {b.count}
              </text>
              <text
                x={x + Math.max(8, barW) / 2}
                y={height - 8}
                textAnchor="middle"
                fontSize="9"
                fill="#94a3b8"
              >
                {b.low.toFixed(2)}
              </text>
            </g>
          );
        })}
        <defs>
          <linearGradient id="energyGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#8b5cf6" />
            <stop offset="100%" stopColor="#0284c7" />
          </linearGradient>
        </defs>
      </svg>
    </div>
  );
}

export default function ResultsCharts({ history, energyDistribution, candidates }) {
  if ((!history || history.length === 0) && (!energyDistribution || energyDistribution.length === 0)) {
    return null;
  }

  const xLabels = (history || []).map((h) => `G${h.generation}`);
  const distSource =
    energyDistribution && energyDistribution.length > 0 ? energyDistribution : candidates;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {history && history.length > 0 && (
        <>
          <LineChart
            title="Candidate Validity Across Generations"
            xLabels={xLabels}
            series={[
              { name: "Validity Rate", color: "#22c55e", values: history.map((h) => h.valid_rate) },
            ]}
          />
          <LineChart
            title="Structural Diversity Across Generations"
            xLabels={xLabels}
            series={[
              { name: "Diversity", color: "#38bdf8", values: history.map((h) => h.diversity_score) },
            ]}
          />
          <LineChart
            title="Fitness Across Generations"
            xLabels={xLabels}
            series={[
              { name: "Best Fitness", color: "#38bdf8", values: history.map((h) => h.best_fitness) },
              { name: "Mean Fitness", color: "#818cf8", values: history.map((h) => h.mean_fitness) },
            ]}
          />
          <LineChart
            title="Adaptive Mutation Rate &amp; Strength vs. Generation"
            xLabels={xLabels}
            series={[
              { name: "Mutation σ", color: "#c084fc", values: history.map((h) => h.mutation_strength) },
              { name: "Mutation Rate", color: "#f59e0b", values: history.map((h) => h.mutation_rate) },
            ]}
          />
          <LineChart
            title="Unique Candidates vs. Generation"
            xLabels={xLabels}
            yFormatter={(v) => Math.round(v).toString()}
            series={[
              { name: "Unique Total", color: "#a855f7", values: history.map((h) => h.unique_candidates_total) },
            ]}
          />
          <LineChart
            title="Relaxation Success Rate Across Generations"
            xLabels={xLabels}
            series={[
              {
                name: "Relax Converged",
                color: "#2dd4bf",
                values: history.map((h) => h.relaxation_success_rate ?? 0),
              },
            ]}
          />
        </>
      )}
      <EnergyHistogram items={distSource} />
    </div>
  );
}
