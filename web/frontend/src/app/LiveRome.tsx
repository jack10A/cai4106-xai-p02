"use client";
import { useRef, useState } from "react";
import { runEdit, type EditInput, type EditResult } from "@/lib/api";

import { useRunSession } from "./RunSession";
import MetricHelp from "./MetricHelp";

type Prompt = Pick<EditInput, "model_name" | "subject" | "continuation" | "target">;

export default function LiveRome(prompt: Prompt) {
  const run = useRunSession();
  const lastRequest = useRef<EditInput | null>(null);
  const [replacement, setReplacement] = useState(" kidney");
  const [control, setControl] = useState("The heart pumps");
  const [layer, setLayer] = useState("5");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<EditResult | null>(null);
  const lastLayer = prompt.model_name === "gpt2-medium" ? 23 : 35;
  async function submit(event: React.FormEvent) {
    event.preventDefault();
    await execute({...prompt, layer: Number(layer), new_target: replacement, control});
  }
  async function execute(request: EditInput) {
    if (!run.start(`ROME edit: ${request.model_name}`)) return;
    lastRequest.current = request;
    run.stage("Loading model, optimizing edit, measuring effects and restoring weights...");
    setBusy(true);
    setError("");
    setResult(null);
    try {
      setResult(await runEdit(request));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Edit failed.");
    } finally {
      setBusy(false); run.finish();
    }
  }
  const percent = (p: number) => (100 * p).toFixed(3) + "%";
  return <section id="live-rome" className="card p-4 md:p-6 mt-5 space-y-3">
    <div>
      <h2 className="font-semibold text-lg">Run a live ROME-style edit</h2>
      <p className="muted mt-1 max-w-3xl">Uses the model, subject, continuation and original answer from the prompt panel. The backend restores the original weights after measuring the edit.</p>
    </div>
    <p className="rounded-lg border border-outline-variant/30 px-3 py-2 text-xs text-on-surface-variant">
      <strong>What this is:</strong> a single-prompt edit using the same optimiser settings as the notebook&apos;s edit sweep
      (25 steps, learning rate 0.05, KL locality weight 0.05 over up to six dataset controls, ridge-regularised key direction).
      It is not the same experiment: the notebook sweep uses its own subject, controls and covariance prompts, so numbers are not interchangeable.
      One prompt and one control cannot show that the edit generalises. It is slower than a plain probe because it also measures drift on the control prompts.
    </p>
    <p className="rounded-lg bg-surface-low px-3 py-2 text-sm">{prompt.model_name} · {prompt.subject}{prompt.continuation}<strong>{prompt.target}</strong></p>
    <form onSubmit={submit} className="grid gap-3 md:grid-cols-3">
      <label className="label">Replacement token<input required className="input mt-1 font-mono" value={replacement} onChange={e=>setReplacement(e.target.value)}/><span className="muted text-xs">Include the leading space before the token.</span></label>
      <label className="label">MLP layer (0–{lastLayer})<MetricHelp label="ROME edit layer" text="Zero-based index of the MLP layer whose weights are rewritten. Layer 0 is the first layer; Medium has 0–23 and Large 0–35. The chosen layer changes both how strongly the replacement is installed and how much unrelated predictions drift." /><input required type="number" min={0} max={lastLayer} className="input mt-1" value={layer} onChange={e=>setLayer(e.target.value)}/><span className="muted text-xs">The layer whose MLP weights are rewritten.</span></label>
      <label className="label">Unrelated control prompt<input required className="input mt-1" value={control} onChange={e=>setControl(e.target.value)}/><span className="muted text-xs">Used to measure collateral change (locality KL).</span></label>
      <button className="btn-primary md:col-span-3 md:justify-self-start md:px-6" disabled={run.busy}>{busy ? "Applying and measuring edit…" : "Run live edit"}</button>
    </form>
    {error && <p role="alert" className="rounded-lg bg-error-container text-on-error-container p-3 text-sm">{error}<button className="btn-secondary mt-2" disabled={run.busy} onClick={() => lastRequest.current && execute(lastRequest.current)}>Retry last edit</button></p>}
    {result && <div aria-live="polite" className="rounded-lg bg-surface-low p-4">
      <h3 className="font-semibold">{result.model} · Layer {result.layer} · {result.prompt}</h3>
      <div className="overflow-x-auto mt-2">
        <table className="w-full text-sm text-left">
          <thead className="text-xs uppercase text-on-surface-variant"><tr><th className="py-1.5 pr-6">Answer</th><th className="py-1.5 pr-6">Before</th><th className="py-1.5">After</th></tr></thead>
          <tbody>
            <tr className="border-t border-outline-variant/20"><td className="py-1.5 pr-6">{result.target} (original)</td><td className="py-1.5 pr-6 font-mono">{percent(result.old_before)}<MetricHelp label="Original answer before edit" text="Model probability of the original answer token on this prompt before changing the weights. This percentage measures next-token probability, not factual accuracy." /></td><td className="py-1.5 font-mono">{percent(result.old_after)}<MetricHelp label="Original answer after edit" text="Probability of the original answer token after the temporary weight edit. A decrease shows that this answer became less likely on this prompt." /></td></tr>
            <tr className="border-t border-outline-variant/20"><td className="py-1.5 pr-6">{result.new_target} (replacement)</td><td className="py-1.5 pr-6 font-mono">{percent(result.new_before)}<MetricHelp label="Replacement before edit" text="Probability of your replacement token before editing. This is the baseline against which its increase is measured." /></td><td className="py-1.5 font-mono">{percent(result.new_after)}<MetricHelp label="Replacement after edit" text="Probability of your replacement token after the temporary edit. A higher value indicates success on this prompt only; it does not establish transfer to other phrasings or medical correctness." /></td></tr>
          </tbody>
        </table>
      </div>
      <p className="muted mt-2">Locality KL on “{result.control}” = {result.locality_kl.toPrecision(4)}<MetricHelp label="Locality KL" />. Smaller values mean the control prediction changed less.</p>
      {result.settings && <p className="muted mt-1 text-xs">Settings used: {result.settings.steps} steps, lr {result.settings.lr}, KL weight {result.settings.kl_weight}, {result.settings.kl_control_prompts} KL control prompts, {result.settings.key_bank_size} covariance keys.</p>}
    </div>}
  </section>;
}
