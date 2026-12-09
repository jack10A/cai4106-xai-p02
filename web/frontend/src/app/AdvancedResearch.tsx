"use client";

import { useEffect, useState } from "react";
import files from "../../public/advanced-research/index.json";

const base = "/advanced-research/";
const views = [
  ["ATE · total effects", "effect_intervals.csv", "total"],
  ["AIE · restoration effects", "effect_intervals.csv", "denoising"],
  ["Noising effects", "effect_intervals.csv", "noising"],
  ["Layer interactions", "effect_intervals.csv", "interaction"],
  ["Pathway severing", "effect_intervals.csv", "severing"],
  ["Editing outcomes", "shared_fact_edits.csv", ""],
  ["Coverage", "coverage.csv", ""],
  ["Within-fact correlations", "within_fact_correlations.csv", ""],
  ["Held-out prediction", "heldout_prediction.csv", ""],
  ["All observations", "observations.csv", ""],
] as const;
type Table = { columns: string[]; rows: string[][] };

export default function AdvancedResearch() {
  const [tab, setTab] = useState(0);
  const [model, setModel] = useState("");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(0);
  const [loaded, setLoaded] = useState<{file: string; table: Table}>();
  const [error, setError] = useState("");
  const [, filename, subset] = views[tab];
  const file = files.find(f => f.path === filename)!;
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    fetch(base + file.view, {signal: controller.signal})
      .then(response => {
        if (!response.ok) throw new Error("Could not load " + filename);
        return response.json();
      })
      .then((table: Table) => { if (!controller.signal.aborted) setLoaded({file: filename, table}); })
      .catch(e => { if (!controller.signal.aborted) setError(String(e)); });
    return () => controller.abort();
  }, [file, filename]);
  const table = loaded?.file === filename ? loaded.table : undefined;
  const columns = table?.columns ?? [];
  const rows = (table?.rows ?? []).filter(row => {
    const field = (name: string) => row[columns.indexOf(name)];
    return (!model || field("model") === model)
      && (!subset || field("kind") === subset || field("direction") === subset)
      && (!search || row.some(value => value.toLowerCase().includes(search.toLowerCase())));
  });
  const visible = columns.map((name, i) => ({name, i})).filter(({i}) => rows.some(row => row[i] !== ""));
  const pageSize = 25;
  return <section id="advanced-results" className="card p-4 md:p-6 mt-5 space-y-4">
    <div>
      <h2 className="text-xl font-semibold">Advanced research results</h2>
      <p className="muted mt-1 max-w-3xl">Both models completed the same five medical facts using seed 17 and three sampled layers per model. The archive contains 120 edit trials.</p>
    </div>
    <div className="grid sm:grid-cols-3 gap-3">
      <label className="label">Analysis<select className="input mt-1" value={tab} onChange={e => {setTab(Number(e.target.value)); setSearch(""); setPage(0);}}>
        {views.map(([name], i) => <option key={name} value={i}>{name}</option>)}
      </select></label>
      <label className="label">Model<select className="input mt-1" value={model} onChange={e => {setModel(e.target.value); setPage(0);}}>
        <option value="">Both models</option><option>gpt2-medium</option><option>gpt2-large</option>
      </select></label>
      <label className="label">Search rows<input className="input mt-1" value={search} onChange={e => {setSearch(e.target.value); setPage(0);}} /></label>
    </div>
    {tab <= 1 && <p className="muted">{tab === 0 ? "ATE averages the clean score minus the corrupted score across facts." : "AIE averages the restored score minus the corrupted score at the displayed site."} The lo and hi columns show the 95% bootstrap interval. The prob metric uses probability units and margin uses target-minus-foil logits.</p>}
    {error ? <p role="alert" className="rounded-lg bg-error-container text-on-error-container p-3 text-sm">{error}</p> : !table ? <p className="text-sm text-on-surface-variant">Loading results…</p> : <>
      <div className="flex flex-wrap items-center gap-3 text-sm">
        <span className="text-on-surface-variant">{rows.length ? `${page * pageSize + 1}–${Math.min((page + 1) * pageSize, rows.length)} of ${rows.length} rows` : "No matching rows"}</span>
        <div className="flex gap-2">
          <button className="btn-secondary !py-1.5 !px-3 text-sm" disabled={!page} onClick={() => setPage(page-1)}>Previous</button>
          <button className="btn-secondary !py-1.5 !px-3 text-sm" disabled={(page+1)*pageSize >= rows.length} onClick={() => setPage(page+1)}>Next</button>
        </div>
        <a className="ml-auto text-sm underline text-primary" href={base+filename} download>Download full CSV</a>
      </div>
      <div className="overflow-auto max-h-[420px] rounded-lg border border-outline-variant/30">
        <table className="min-w-full text-left text-xs">
          <thead className="sticky top-0 z-10 bg-surface-high text-on-surface-variant"><tr>{visible.map(c => <th key={c.name} className="whitespace-nowrap px-3 py-2 font-semibold">{c.name}</th>)}</tr></thead>
          <tbody>{rows.slice(page*pageSize,(page+1)*pageSize).map((row,i) => <tr key={i} className="border-t border-outline-variant/20 odd:bg-surface-low/40 hover:bg-primary-fixed/40">
            {visible.map(c => {
              const value = row[c.i];
              const isNumber = /^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(value);
              const display = value === "" ? "—" : /^-?\d+\.\d{5,}(e[+-]?\d+)?$/i.test(value) ? Number(value).toPrecision(5) : value;
              return <td key={c.name} title={value} className={`px-3 py-1.5 ${isNumber ? "font-mono tabular-nums text-right" : "whitespace-nowrap"}`}>{display}</td>;
            })}
          </tr>)}</tbody>
        </table>
      </div>
    </>}
    <details className="rounded-lg bg-surface-low p-3"><summary className="cursor-pointer text-sm font-medium">Saved edit transfer plot and run settings</summary>
      <img className="mt-3 rounded-md" src={base+"edit_transfer.png"} loading="lazy" alt="Held-out rewrite probability gain versus locality KL across both models" />
      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm">{files.filter(f=>f.config).map(f=><a className="underline text-primary" key={f.path} href={base+f.path} download>{f.config?.model} configuration</a>)}</div>
    </details>
  </section>;
}
