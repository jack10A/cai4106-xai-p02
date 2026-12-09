"use client";
import { useState } from "react";
import trace from "../../public/landing/medium-heart-trace.json";

export default function LandingPreview() {
  const [method, setMethod] = useState<"gaussian" | "swap">("gaussian");
  const [selected, setSelected] = useState<{layer: number; token: number} | null>(null);
  const grid = trace.grids[method].hook_mlp_out;
  const maximum = Math.max(...grid.flat());
  const minimum = Math.min(...grid.flat());
  const base = method === "gaussian" ? trace.metrics.p_corrupt : trace.metrics.p_swap;
  const peak = grid.flatMap((row, layer) => row.map((value, token) => ({value, layer, token}))).reduce((a,b) => a.value > b.value ? a : b);
  const point = selected ?? peak;
  const labels = trace.tokens.labels.map(token => token === "<|endoftext|>" ? "BOS" : token.trim());
  return <figure className="landing-preview">
    <figcaption className="landing-preview-top"><span className="landing-recorded">RECORDED REAL RUN</span><span>GPT-2 Medium · CPU</span></figcaption>
    <div className="landing-prompt"><span>THE PROMPT</span><p>The heart pumps <strong>blood</strong></p></div>
    <div className="landing-chart-heading"><div><h2>Restoring the answer</h2><p>MLP output · Layer window radius 2</p></div><div className="landing-toggle" aria-label="Corruption method">{(["gaussian", "swap"] as const).map(m => <button key={m} aria-pressed={method===m} onClick={() => {setMethod(m);setSelected(null);}}>{m === "gaussian" ? "Gaussian" : "Swap"}</button>)}</div></div>
    <div className="landing-chart">
      <div className="landing-axis-title">LAYER</div>
      <div className="landing-heatmap" role="group" aria-label={`${method} MLP restoration probabilities; select a cell for its value`}>
        <div className="landing-heatmap-row landing-token-labels"><span />{labels.map((label,i) => <span key={i}>{label}</span>)}</div>
        {grid.map((row,layer) => <div className="landing-heatmap-row" key={layer}><span className="landing-layer-label">{layer % 4 === 0 || layer===23 ? layer : ""}</span>{row.map((value,token) => {
          const strength = (value-minimum)/Math.max(maximum-minimum,1e-12);
          return <button key={token} aria-label={`Layer ${layer}, ${labels[token]}: ${(value*100).toFixed(2)}% target probability`} aria-pressed={point.layer===layer && point.token===token} title={`L${layer} · ${labels[token]} · ${(value*100).toFixed(2)}%`} style={{backgroundColor: `rgb(${Math.round(242-170*strength)},${Math.round(239-198*strength)},${Math.round(254-100*strength)})`}} onClick={() => setSelected({layer,token})} />;
        })}</div>)}
      </div>
    </div>
    <div className="landing-chart-legend"><span>{(minimum*100).toFixed(1)}%</span><i /><span>{(maximum*100).toFixed(1)}%</span><span>Restored target probability</span></div>
    <p className="landing-cell-detail" aria-live="polite">Layer <strong>{point.layer}</strong> · token <strong>{labels[point.token]}</strong> · <strong>{(grid[point.layer][point.token]*100).toFixed(2)}%</strong> restored probability</p>
    <div className="landing-baselines"><div><span>Clean answer</span><strong>{(trace.metrics.p_clean*100).toFixed(2)}%</strong></div><div><span>{method === "gaussian" ? "After noise" : "After subject swap"}</span><strong>{(base*100).toFixed(2)}%</strong></div><div><span>Restore-all check</span><strong>Passed</strong></div></div>
    <p className="landing-preview-note">One prompt, seed 7, noise multiplier 3. Swap subject: “The liver”. Cell colors rescale for each method. This saved example does not run inference.</p>
    <a className="landing-download" href="/landing/medium-heart-trace.json" download>Download this trace (JSON)</a>
  </figure>;
}
