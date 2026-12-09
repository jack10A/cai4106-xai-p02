"use client";
import dynamic from "next/dynamic";
import { useMemo, useState } from "react";
import type { Comp, HeadAttribution, TraceMode, TraceResponse } from "@/lib/api";
import MetricHelp from "./MetricHelp";

const Plot: any = dynamic(() => import("react-plotly.js"), { ssr: false });
const COMPS: Comp[] = ["hook_resid_pre", "hook_mlp_out", "hook_attn_out"];
const SHORT: Record<Comp, string> = { hook_resid_pre: "resid_pre", hook_mlp_out: "mlp_out", hook_attn_out: "attn_out" };

function gridPeak(grid: number[][] | undefined) {
  if (!grid || !grid.length) return null;
  let best = { layer: 0, token: 0, value: Number.NEGATIVE_INFINITY };
  grid.forEach((row, layer) => row.forEach((value, token) => { if (value > best.value) best = { layer, token, value }; }));
  return best;
}

function topHeads(heads: HeadAttribution | undefined, n = 5) {
  if (!heads) return [];
  const cells: Array<{ layer: number; head: number; attr: number }> = [];
  heads.attribution.forEach((row, layer) => row.forEach((attr, head) => cells.push({ layer, head, attr })));
  return cells.sort((a, b) => b.attr - a.attr).slice(0, n);
}

/** Share of the real clean-minus-corrupt gap that the summed linear head estimate accounts for. */
function coverage(heads: HeadAttribution | undefined) {
  if (!heads) return null;
  const gap = heads.p_clean - heads.p_corrupt;
  if (Math.abs(gap) < 1e-9) return null;
  const total = heads.attribution.reduce((acc, row) => acc + row.reduce((a, b) => a + b, 0), 0);
  return total / gap;
}

export default function MetricCheck({ result }: { result: TraceResponse }) {
  const [mode, setMode] = useState<TraceMode>("gaussian");
  const ld = result.grids_logit_diff;
  const stats = result.metrics_logit_diff;

  type PeakPair = { p: ReturnType<typeof gridPeak>; l: ReturnType<typeof gridPeak> };
  type Row = { comp: Comp; gaussian: PeakPair; swap: PeakPair };
  const rows: Row[] = useMemo(() => {
    if (!ld) return [];
    return COMPS.map((c) => ({
      comp: c,
      gaussian: { p: gridPeak(result.grids.gaussian[c]), l: gridPeak(ld.gaussian[c]) },
      swap: { p: gridPeak(result.grids.swap[c]), l: gridPeak(ld.swap[c]) },
    }));
  }, [result, ld]);

  if (!ld || !stats) {
    return (
      <div className="card p-4 min-w-0 xl:col-span-2">
        <h3 className="font-semibold">Metric check: probability vs logit difference</h3>
        <p className="text-sm text-on-surface-variant mt-1">Run a new trace to compute this panel (this saved result predates it).</p>
      </div>
    );
  }

  const covProb = coverage(result.heads);
  const covLd = coverage(result.heads_logit_diff);
  const top1 = result.top1;
  const gap = mode === "gaussian" ? stats.gaussian_gap : stats.swap_gap;
  const weakGap = gap < 1;
  const movedCount = rows.reduce((n, r) => n + (["gaussian", "swap"] as const).filter((m) => {
    const p = r[m].p, l = r[m].l;
    return p && l && (p.layer !== l.layer || p.token !== l.token);
  }).length, 0);

  const pct = (x: number | null) => (x == null ? "—" : `${(100 * x).toFixed(0)}%`);
  const headLine = (c: { layer: number; head: number; attr: number }) => `L${c.layer}·H${c.head}`;

  return (
    <div className="card p-4 min-w-0 xl:col-span-2">
      <div className="flex flex-wrap items-start justify-between gap-3 mb-2">
        <div>
          <h3 className="font-semibold">Metric check: probability vs logit difference
            <MetricHelp label="Logit difference" text="logit(target) − logit(foil) at the final position. Probabilities flatten near 0 and 1, which can hide or exaggerate where restoration helps; the logit difference stays linear. If the peaks and head ranking agree under both metrics, the localisation does not depend on the metric choice (Zhang & Nanda, 2024)." />
          </h3>
          <p className="text-xs text-on-surface-variant mt-0.5 max-w-3xl">
            Same traces, scored two ways. Logit-difference cells show <strong>recovery</strong>: 0 = the corrupted run, 1 = the clean run.
            Foil token: <span className="font-mono">“{stats.foil}”</span>{stats.foil_auto ? " (automatic: strongest non-target prediction on the swap prompt; set your own in Advanced settings)" : " (chosen by you)"}.
          </p>
        </div>
        <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1">
          {(["gaussian", "swap"] as const).map((m) => (
            <button key={m} aria-pressed={mode === m} className={`chip ${mode === m ? "chip-active" : "chip-inactive"} !rounded-md text-xs`} onClick={() => setMode(m)}>
              {m === "gaussian" ? "Gaussian" : "Swap"}
            </button>
          ))}
        </div>
      </div>

      {top1 && (
        <p className={`rounded-lg px-3 py-2 text-sm mb-3 ${top1.is_top1 ? "bg-surface-low" : "bg-error-container text-on-error-container"}`}>
          <strong>Competence:</strong> on the clean prompt the model&apos;s top prediction is “{top1.top1_token.trim()}” ({(100 * top1.top1_p).toFixed(1)}%).
          The target “{result.input.target.trim()}” has rank {top1.target_rank} ({(100 * top1.target_p).toFixed(1)}%)
          {top1.is_top1 ? " — the model answers this fact correctly." : " — the model does not rank it first, so a trace of this fact is weaker evidence."}
        </p>
      )}

      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mb-3 text-sm">
        {[
          ["Clean logit diff", stats.clean.toFixed(2)],
          [mode === "gaussian" ? "Corrupted logit diff" : "Swap logit diff", (mode === "gaussian" ? stats.corrupt : stats.swap).toFixed(2)],
          ["Gap to recover", gap.toFixed(2)],
          ["Peaks that differ by metric", `${movedCount} of 6`],
        ].map(([label, value]) => (
          <div key={label} className="rounded-lg bg-surface-low p-2"><div className="text-xs text-on-surface-variant">{label}</div><div className="font-mono font-semibold">{value}</div></div>
        ))}
      </div>
      {weakGap && (
        <p role="alert" className="rounded-lg bg-error-container text-on-error-container p-2 text-xs mb-3">
          The corrupted run barely lowers the logit difference (gap {gap.toFixed(2)}), so recovery fractions are unstable. Try a stronger corruption or a different foil.
        </p>
      )}

      <div className="grid gap-3 lg:grid-cols-3 min-w-0 mb-3">
        {COMPS.map((c) => (
          <div key={c} className="min-w-0 rounded-lg bg-surface-lowest/70 p-2 border border-transparent">
            <div className="font-mono text-xs font-semibold mb-1">{c}</div>
            <Plot
              data={[{
                type: "heatmap", z: ld[mode][c], x: result.tokens.labels.map((t) => (/endoftext/i.test(t) ? "BOS" : t)), showscale: false,
                colorscale: [[0, "#fbfaff"], [0.2, "#ede9fe"], [0.45, "#c084fc"], [0.75, "#9333ea"], [1, "#6b21a8"]],
                zmin: 0, zmax: 1,
                hovertemplate: "Layer %{y}<br>Token %{x}<br>Recovery %{z:.2f}<extra></extra>",
              }]}
              layout={{ autosize: true, height: 230, margin: { l: 34, r: 6, t: 4, b: 58 }, xaxis: { tickangle: -60, tickfont: { size: 9 } }, yaxis: { title: { text: "layer" }, tickfont: { size: 9 } }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" }}
              config={{ responsive: true, displaylogo: false }}
              style={{ width: "100%" }}
            />
          </div>
        ))}
      </div>
      <p className="text-xs text-on-surface-variant mb-3">Colour is clipped to 0–1; recovery can be negative or exceed 1 (see hover values).</p>

      <div className="overflow-x-auto mb-3">
        <table className="w-full text-sm text-left">
          <caption className="text-left text-xs text-on-surface-variant pb-1">Peak (layer · token) under each metric. A difference means the metric choice changes where the strongest restoration is.</caption>
          <thead className="text-xs uppercase text-on-surface-variant">
            <tr><th className="py-1.5 pr-4">Component</th><th className="py-1.5 pr-4">Gaussian · probability</th><th className="py-1.5 pr-4">Gaussian · logit diff</th><th className="py-1.5 pr-4">Swap · probability</th><th className="py-1.5">Swap · logit diff</th></tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const cell = (m: "gaussian" | "swap", which: "p" | "l") => {
                const x = r[m][which];
                return x ? `L${x.layer} · ${(/endoftext/i.test(result.tokens.labels[x.token] ?? "") ? "BOS" : (result.tokens.labels[x.token] ?? x.token))}` : "—";
              };
              const differs = (m: "gaussian" | "swap") => {
                const p = r[m].p, l = r[m].l;
                return !!p && !!l && (p.layer !== l.layer || p.token !== l.token);
              };
              return (
                <tr key={r.comp} className="border-t border-outline-variant/20">
                  <td className="py-1.5 pr-4 font-mono">{SHORT[r.comp]}</td>
                  <td className="py-1.5 pr-4 font-mono">{cell("gaussian", "p")}</td>
                  <td className={`py-1.5 pr-4 font-mono ${differs("gaussian") ? "font-semibold text-tertiary" : ""}`}>{cell("gaussian", "l")}{differs("gaussian") ? " ≠" : ""}</td>
                  <td className="py-1.5 pr-4 font-mono">{cell("swap", "p")}</td>
                  <td className={`py-1.5 font-mono ${differs("swap") ? "font-semibold text-tertiary" : ""}`}>{cell("swap", "l")}{differs("swap") ? " ≠" : ""}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {result.heads && result.heads_logit_diff && (
        <div className="rounded-lg bg-surface-low p-3 text-sm">
          <div className="font-medium mb-1">Head attribution under each metric (seed {result.ablation_seed ?? 0})
            <MetricHelp label="Linear coverage" text="Attribution patching adds up each head's first-order effect. If the sum is close to the real clean − corrupt gap, the linear approximation is trustworthy; far below (or above) means the estimate saturates or over-attributes. Probability saturates near 0 and 1; the logit difference avoids that but depends on the foil you choose, so try more than one foil before trusting either." />
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            <div>
              <div className="text-xs text-on-surface-variant">Probability objective</div>
              <div>Summed estimate covers <strong>{pct(covProb)}</strong> of the real gap</div>
              <div className="font-mono text-xs mt-1">{topHeads(result.heads).map(headLine).join("  ")}</div>
            </div>
            <div>
              <div className="text-xs text-on-surface-variant">Logit-difference objective</div>
              <div>Summed estimate covers <strong>{pct(covLd)}</strong> of the real gap</div>
              <div className="font-mono text-xs mt-1">{topHeads(result.heads_logit_diff).map(headLine).join("  ")}</div>
            </div>
          </div>
          <p className="text-xs text-on-surface-variant mt-2">
            Closer to 100% = a more trustworthy linear estimate. Values far from 100% (well below or well above) mean the ranking is only a rough shortlist; re-trace the top heads with real restoration before relying on them.
          </p>
        </div>
      )}
    </div>
  );
}
