"use client";
import { useEffect, useState } from "react";
import { getExtraStats, type ExtraStatsResponse, type ExtraStatsRow } from "@/lib/api";
import MetricHelp from "./MetricHelp";

const DATASETS: Array<[string, string]> = [
  ["core_main", "Core, main set"], ["core_strict", "Core, strict swap subset"],
  ["extended_main", "Extended, main set"], ["extended_top1_only", "Extended, top-1 only"],
];
const COMP_SHORT: Record<string, string> = { hook_resid_pre: "resid_pre", hook_mlp_out: "mlp_out", hook_attn_out: "attn_out" };
const ci = (x: [number, number]) => `[${x[0].toFixed(2)}, ${x[1].toFixed(2)}]`;
const excludesZero = (x: [number, number]) => x[0] > 0 || x[1] < 0;

export default function ExtraStats() {
  const [data, setData] = useState<ExtraStatsResponse | null>(null);
  const [error, setError] = useState("");
  const [model, setModel] = useState<"gpt2-medium" | "gpt2-large">("gpt2-medium");
  useEffect(() => { getExtraStats().then(setData).catch((e) => setError(e?.message || "Could not load extra statistics")); }, []);

  if (error) return <section className="card p-4 mt-5"><p role="alert" className="text-sm">{error}</p></section>;
  if (!data) return <section className="card p-4 mt-5"><p className="text-sm text-on-surface-variant">Loading…</p></section>;
  if (!data.available || !data.results) {
    return <section className="card p-4 mt-5"><h2 className="font-semibold">Extra statistics</h2><p className="text-sm text-on-surface-variant mt-1">{data.message}</p></section>;
  }
  const rows = data.results.filter((r) => r.model === model);
  const top1 = data.top1?.[model];
  const repro = (data.notebook_reproduction_check || []).every((c) => c.ok);

  return (
    <section className="card p-4 md:p-6 mt-5 space-y-4" aria-labelledby="extra-title">
      <div>
        <h2 id="extra-title" className="font-semibold text-lg">Extra statistics on the saved results</h2>
        <p className="text-sm text-on-surface-variant max-w-3xl mt-1">
          Computed afterwards from the saved per-prompt peak layers; no experiment was rerun. Shift = swap peak layer − Gaussian peak layer, averaged over prompts (positive = the peak sits later under swap).
          {repro ? " The script first reproduced the notebook's mean shifts exactly before computing anything new." : " Warning: the reproduction check failed."}
        </p>
      </div>
      <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1">
        {(["gpt2-medium", "gpt2-large"] as const).map((m) => (
          <button key={m} aria-pressed={model === m} className={`chip ${model === m ? "chip-active" : "chip-inactive"} !rounded-md text-xs`} onClick={() => setModel(m)}>{m}</button>
        ))}
      </div>

      <div className="grid gap-3 md:grid-cols-3 text-sm">
        <div className="rounded-lg bg-surface-low p-3"><div className="font-medium">Cluster-aware interval<MetricHelp label="Cluster bootstrap" text="Prompts that share a continuation (template) are not independent. This interval resamples whole templates instead of single prompts, so it is wider when prompts within a template behave alike. Category clusters are few (4–5), so that interval is only indicative." /></div><p className="text-xs text-on-surface-variant mt-1">Template clusters replace single prompts as the resampling unit ({data.bootstrap?.n_resamples.toLocaleString()} resamples).</p></div>
        <div className="rounded-lg bg-surface-low p-3"><div className="font-medium">Equivalence (TOST)<MetricHelp label="Equivalence" text="'No significant shift' is not 'a small shift'. Here the shift counts as small only if its 90% interval lies entirely inside ± the margin (equivalent to two one-sided tests at 5%). The margin is a judgment call; 2 layers equals the restoration window radius." /></div><p className="text-xs text-on-surface-variant mt-1">Margins of ±1 and ±2 layers; ±2 is the window radius, the design&apos;s resolution limit.</p></div>
        <div className="rounded-lg bg-surface-low p-3"><div className="font-medium">Top-1 robustness</div><p className="text-xs text-on-surface-variant mt-1">{top1 ? `${top1.extended_main_top1_n} of ${top1.extended_main_n} extended prompts (${(100 * top1.extended_main_top1_share).toFixed(0)}%) rank the answer first; the "top-1 only" rows repeat the analysis on them.` : ""}</p></div>
      </div>

      {DATASETS.map(([key, label]) => {
        const part: ExtraStatsRow[] = rows.filter((r) => r.dataset === key);
        if (!part.length) return null;
        return (
          <div key={key} className="overflow-x-auto">
            <h3 className="font-medium text-sm mb-1">{label} <span className="text-on-surface-variant font-normal">(n = {part[0].n_prompts})</span></h3>
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-on-surface-variant">
                <tr><th className="py-1.5 pr-4">Component</th><th className="py-1.5 pr-4">Mean shift</th><th className="py-1.5 pr-4">95% CI, prompts</th><th className="py-1.5 pr-4">95% CI, templates</th><th className="py-1.5 pr-4">Within ±1 layer?</th><th className="py-1.5 pr-4">Within ±2 layers?</th><th className="py-1.5">TOST p (±2, Holm)</th></tr>
              </thead>
              <tbody>
                {part.map((r) => (
                  <tr key={r.component} className="border-t border-outline-variant/20">
                    <td className="py-1.5 pr-4 font-mono">{COMP_SHORT[r.component]}</td>
                    <td className="py-1.5 pr-4 font-mono">{r.mean_shift_layers >= 0 ? "+" : ""}{r.mean_shift_layers.toFixed(2)}</td>
                    <td className="py-1.5 pr-4 font-mono">{ci(r.ci95_prompt)}</td>
                    <td className={`py-1.5 pr-4 font-mono ${excludesZero(r.ci95_template) ? "font-semibold" : ""}`}>{ci(r.ci95_template)}{excludesZero(r.ci95_template) ? " ≠0" : ""}</td>
                    <td className="py-1.5 pr-4">{r.equivalent_ci90_template_margin1 ? "yes" : "not shown"}</td>
                    <td className="py-1.5 pr-4">{r.equivalent_ci90_template_margin2 ? "yes" : "not shown"}</td>
                    <td className="py-1.5 font-mono">{r.tost_p_prompt_margin2_holm < 0.001 ? "<0.001" : r.tost_p_prompt_margin2_holm.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );
      })}
      <p className="text-xs text-on-surface-variant max-w-3xl">
        How to read: &quot;≠0&quot; marks an interval that excludes zero even after allowing for shared templates. &quot;not shown&quot; means equivalence was not demonstrated, which is not evidence of a difference.
        The two equivalence columns use the template-cluster interval; the TOST p-value treats prompts as independent and so can disagree with them.
        {" "}{data.equivalence?.margin_note}
      </p>
    </section>
  );
}
