"use client";

import dynamic from "next/dynamic";
import Link from "next/link";
import { RunSession, useRunSession } from "./RunSession";
import LiveRome from "./LiveRome";
import MetricHelp from "./MetricHelp";
import AdvancedResearch from "./AdvancedResearch";
import MetricCheck from "./MetricCheck";
import ExtraStats from "./ExtraStats";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiAssetUrl, getExperimentResults, getRomeResults, health, runParaphraseTest, runTrace, validateTrace, type Comp, type ExperimentArtifact, type ExperimentResultsResponse, type ParaphraseTestResponse, type Peak, type RomeResultsResponse, type TraceMode, type TraceResponse } from "@/lib/api";

const Plot: any = dynamic(() => import("react-plotly.js"), { ssr: false });

const COMPS: Comp[] = ["hook_resid_pre", "hook_mlp_out", "hook_attn_out"];
const COMP_SHORT: Record<Comp, string> = { hook_resid_pre: "resid_pre", hook_mlp_out: "mlp_out", hook_attn_out: "attn_out" };
type ViewMode = "focus" | "all" | "compare";
type ModelName = "gpt2-medium" | "gpt2-large";

const DEFAULTS = {
  subject: "Hepatitis",
  continuation: " is an inflammation of the",
  target: " liver",
  swap_subject: "Glaucoma",
  noise_mult: 3.0,
  window: 2,
  seed: 0,
};
const STORAGE_KEY = "xai:lastTrace:v1";

function fmt(n: number | null | undefined, d = 4) { if (n == null || Number.isNaN(n)) return "—"; return n.toFixed(d); }
function prettyToken(t: string) { return /endoftext/i.test(t) ? "BOS" : t.replace(/\u2581/g, " "); }
function pct(n: number | null | undefined) { if (n == null || Number.isNaN(n)) return "—"; return `${n.toFixed(1)}%`; }
function clamp01(x: number) { return Math.max(0, Math.min(1, x)); }
function gridPeak(grid: number[][]) {
  let best = { layer: 0, token: 0, value: Number.NEGATIVE_INFINITY };
  grid.forEach((row, layer) => row.forEach((value, token) => { if (value > best.value) best = { layer, token, value }; }));
  return best;
}

export default function Page() { return <RunSession><Workspace /></RunSession>; }

function Workspace() {
  const run = useRunSession();
  const [modelName, setModelName] = useState<ModelName>("gpt2-medium");
  const [subject, setSubject] = useState(DEFAULTS.subject);
  const [continuation, setContinuation] = useState(DEFAULTS.continuation);
  const [target, setTarget] = useState(DEFAULTS.target);
  const [swapSubject, setSwapSubject] = useState(DEFAULTS.swap_subject);
  const [noiseMult, setNoiseMult] = useState(DEFAULTS.noise_mult);
  const [windowSize, setWindowSize] = useState(DEFAULTS.window);
  const [foil, setFoil] = useState("");
  const [seed, setSeed] = useState(DEFAULTS.seed);
  const [seedCount, setSeedCount] = useState(1);
  const [presetChoice, setPresetChoice] = useState("");
  const subjectInput = useRef<HTMLInputElement | null>(null);

  const [mode, setMode] = useState<TraceMode>("gaussian");
  const [comp, setComp] = useState<Comp>("hook_mlp_out");
  const [viewMode, setViewMode] = useState<ViewMode>("focus");
  const [selectedLayer, setSelectedLayer] = useState(14);
  const [selectedToken, setSelectedToken] = useState(1);
  const [highlightTop5, setHighlightTop5] = useState(true);

  const [result, setResult] = useState<TraceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [validation, setValidation] = useState<any>(null);
  const [backend, setBackend] = useState<any>(null);
  const [romeResults, setRomeResults] = useState<RomeResultsResponse | null>(null);
  const [romeResultsError, setRomeResultsError] = useState<string | null>(null);
  const [romeResultsLoading, setRomeResultsLoading] = useState(false);
  const [experimentResults, setExperimentResults] = useState<ExperimentResultsResponse | null>(null);
  const [experimentResultsError, setExperimentResultsError] = useState<string | null>(null);
  const [experimentResultsLoading, setExperimentResultsLoading] = useState(false);
  const [compareResults, setCompareResults] = useState<{ medium: TraceResponse; large: TraceResponse } | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [compareComp, setCompareComp] = useState<Comp>("hook_resid_pre");
  const [compareMode, setCompareMode] = useState<TraceMode>("gaussian");
  const [overviewModel, setOverviewModel] = useState("all");
  const [overviewCategory, setOverviewCategory] = useState("all");
  const [overviewComponent, setOverviewComponent] = useState("all");
  const [overviewExperiment, setOverviewExperiment] = useState("all");
  const [romeModelFilter, setRomeModelFilter] = useState("all");
  const [romeConditionFilter, setRomeConditionFilter] = useState("all");

  const [showGuide, setShowGuide] = useState(false);
  const [mobileInputOpen, setMobileInputOpen] = useState(true);
  const [restoredAt, setRestoredAt] = useState<string | null>(null);
  const [traceCache, setTraceCache] = useState<"hit" | "miss" | null>(null);
  const [paraTest, setParaTest] = useState<ParaphraseTestResponse | null>(null);
  const [paraLoading, setParaLoading] = useState(false);
  const [paraError, setParaError] = useState<string | null>(null);
  const plotRefs = useRef<Partial<Record<Comp, any>>>({});
  const heatmapCardRef = useRef<HTMLDivElement | null>(null);

  // Heatmap reveal controls
  const [drawMax, setDrawMax] = useState(23);
  const [isDrawing, setIsDrawing] = useState(false);
  const [drawSpeed, setDrawSpeed] = useState(1);
  const drawTimer = useRef<any>(null);

  const maxLayer = (result?.meta.n_layers ?? (modelName === "gpt2-large" ? 36 : 24)) - 1;

  const payload = useMemo(() => ({
    model_name: modelName,
    subject, continuation, target, swap_subject: swapSubject,
    noise_mult: noiseMult, window: windowSize, seed,
    seeds: Array.from({ length: seedCount }, (_, i) => seed + i),
    foil: foil.trim() ? foil : "",
  }), [modelName, subject, continuation, target, swapSubject, noiseMult, windowSize, seed, seedCount, foil]);

  useEffect(() => { health().then(setBackend).catch(() => setBackend({ ok: false })); }, []);

  // Restore the last completed trace from this browser so a reload does not
  // throw away a 1-2 minute CPU run.
  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      const res = saved?.result;
      const p = saved?.payload;
      if (saved?.v !== 2 || !res?.grids || !res?.meta || !p) return;
      setModelName(p.model_name === "gpt2-large" ? "gpt2-large" : "gpt2-medium");
      setSubject(p.subject ?? DEFAULTS.subject);
      setContinuation(p.continuation ?? DEFAULTS.continuation);
      setTarget(p.target ?? DEFAULTS.target);
      setSwapSubject(p.swap_subject ?? DEFAULTS.swap_subject);
      setNoiseMult(typeof p.noise_mult === "number" ? p.noise_mult : DEFAULTS.noise_mult);
      setWindowSize(typeof p.window === "number" ? p.window : DEFAULTS.window);
      setSeed(typeof p.seed === "number" ? p.seed : DEFAULTS.seed);
      setSeedCount(Array.isArray(p.seeds) && p.seeds.length ? p.seeds.length : 1);
      setResult(res);
      setDrawMax((res.meta.n_layers ?? 24) - 1);
      setRestoredAt(typeof saved.at === "string" ? saved.at : null);
    } catch {
      /* ignore malformed or unavailable storage */
    }
  }, []);

  const persistTrace = (res: TraceResponse, request: typeof payload) => {
    try {
      const clean: any = { ...res };
      delete clean._cache;
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ v: 2, at: new Date().toISOString(), payload: request, result: clean }));
    } catch {
      /* storage may be full or blocked; the trace still works */
    }
  };

  const clearSavedRun = () => {
    try { window.localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
    setRestoredAt(null);
    setTraceCache(null);
    setResult(null);
  };

  const refreshRomeResults = useCallback(async () => {
    setRomeResultsLoading(true);
    setRomeResultsError(null);
    try { setRomeResults(await getRomeResults()); }
    catch (e: any) { setRomeResultsError(e?.message || "Could not load ROME results"); }
    finally { setRomeResultsLoading(false); }
  }, []);
  useEffect(() => { refreshRomeResults(); }, [refreshRomeResults]);

  const refreshExperimentResults = useCallback(async () => {
    setExperimentResultsLoading(true);
    setExperimentResultsError(null);
    try { setExperimentResults(await getExperimentResults()); }
    catch (e: any) { setExperimentResultsError(e?.message || "Could not load notebook artifacts"); }
    finally { setExperimentResultsLoading(false); }
  }, []);
  useEffect(() => { refreshExperimentResults(); }, [refreshExperimentResults]);

  useEffect(() => {
    setValidation(null);
    if (run.busy) return;
    let active = true;
    const t = setTimeout(async () => {
      try {
        const v = await validateTrace(payload);
        if (active && v.model_name === modelName) {
          setValidation(v);
          if (v.same_length && v.target_token_count === 1) setError((e) => (e?.includes("token length mismatch") ? null : e));
        }
      } catch { /* ignore */ }
    }, 250);
    return () => { active = false; clearTimeout(t); };
  }, [payload, modelName, run.busy]);

  const tokenMismatch = validation ? !validation.same_length : false;
  const canRun = Boolean(subject.trim() && continuation.trim() && target.trim() && swapSubject.trim()) && !tokenMismatch && (validation ? validation.target_token_count === 1 : true);

  const tokenLabels: string[] = (result?.tokens.labels || validation?.prompt_labels || []).map(prettyToken);
  const pClean = result?.metrics.p_clean ?? 0;
  const pBase = mode === "gaussian" ? (result?.metrics.p_corrupt ?? 0) : (result?.metrics.p_swap ?? 0);
  const activeGridRaw = result ? result.grids[mode][comp] : null;
  const peak = result ? result.peaks[mode] : null;

  // draw sequence mask
  const activeGrid = useMemo(() => {
    if (!activeGridRaw) return null;
    return activeGridRaw.map((row, l) => (l <= drawMax ? row : row.map(() => 0)));
  }, [activeGridRaw, drawMax]);

  useEffect(() => {
    if (peak) { setSelectedLayer(peak.layer); setSelectedToken(peak.token_pos); setComp(peak.component); }
  }, [result]); // on new result

  useEffect(() => { if (peak) { setSelectedLayer(peak.layer); setSelectedToken(peak.token_pos); } }, [mode]); // eslint-disable-line

  useEffect(() => () => { if (drawTimer.current) clearInterval(drawTimer.current); }, []);

  const selected = useMemo(() => {
    if (!activeGridRaw) return null;
    const v = activeGridRaw[selectedLayer]?.[selectedToken];
    if (v === undefined) return null;
    const denom = pClean - pBase;
    const recovery_pct = Math.abs(denom) > 1e-12 ? Math.max(0, ((v - pBase) / denom) * 100) : 0;
    const flat = activeGridRaw.flat().slice().sort((a, b) => b - a);
    const rank = flat.findIndex((x) => x === v) + 1;
    return { restored_p: v, delta_vs_corrupt: v - pBase, delta_vs_clean: v - pClean, recovery_pct, rank, total: flat.length };
  }, [activeGridRaw, selectedLayer, selectedToken, pBase, pClean]);

  const layerScores = useMemo(() => activeGridRaw ? activeGridRaw.map((r) => Math.max(...r)) : Array.from({ length: maxLayer + 1 }, () => 0), [activeGridRaw, maxLayer]);

  const hotspots = useMemo(() => {
    if (!activeGridRaw) return [] as Array<{ layer: number; token: number; value: number; delta: number; recovery: number }>;
    const cells: Array<{ layer: number; token: number; value: number }> = [];
    activeGridRaw.forEach((row, layer) => row.forEach((value, token) => {
      if (Number.isFinite(value)) cells.push({ layer, token, value });
    }));
    cells.sort((a, b) => b.value - a.value);
    const denom = pClean - pBase;
    return cells.slice(0, 10).map((c) => ({
      ...c,
      delta: c.value - pBase,
      recovery: Math.abs(denom) > 1e-12 ? Math.max(0, ((c.value - pBase) / denom) * 100) : 0,
    }));
  }, [activeGridRaw, pBase, pClean]);

  // Necessity curves: % of the clean→corrupt gap that reappears when the clean
  // activation at the subject positions is swapped for its corrupted twin.
  const necessityCurves = useMemo(() => {
    if (!result?.ablation || !result?.metrics) return null;
    const denom = result.metrics.p_clean - result.metrics.p_corrupt;
    return COMPS.map((c) => {
      const vals = result.ablation![c]?.subject ?? [];
      return {
        comp: c,
        y: vals.map((v) => (Math.abs(denom) > 1e-12 ? Math.max(0, ((result.metrics.p_clean - v) / denom) * 100) : 0)),
      };
    });
  }, [result]);

  // First layer whose lens readout clears the corrupted baseline.
  const lensDecisionLayer = useMemo(() => {
    const arr = result?.lens?.p_target_by_layer;
    if (!arr?.length) return 0;
    const threshold = result!.metrics.p_corrupt;
    for (let i = 0; i < arr.length; i++) if (arr[i] > threshold) return i;
    return arr.length - 1;
  }, [result]);

  // Attention knockout vs MLP ablation, both expressed
  // as the share of the clean→corrupt gap lost under the intervention.
  const knockoutCurves = useMemo(() => {
    if (!result?.knockout?.p_target_by_layer?.length || !result?.metrics) return null;
    const { p_clean, p_corrupt } = result.metrics;
    const denom = p_clean - p_corrupt;
    if (Math.abs(denom) <= 1e-12) return null;
    const pct = (p: number) => Math.max(0, ((p_clean - p) / denom) * 100);
    const mlp = result.ablation?.hook_mlp_out?.subject ?? null;
    return {
      knockout: result.knockout.p_target_by_layer.map(pct),
      mlpStorage: mlp ? mlp.map(pct) : null,
    };
  }, [result]);

  const seedSpread = useMemo(() => {
    if (!result || mode !== "gaussian" || !result.grids_per_seed?.length) return null;
    const vals = result.grids_per_seed
      .map((g) => g[comp]?.[selectedLayer]?.[selectedToken])
      .filter((v): v is number => typeof v === "number");
    if (!vals.length) return null;
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    return { min: Math.min(...vals), max: Math.max(...vals), mean, n: vals.length };
  }, [result, mode, comp, selectedLayer, selectedToken]);

  const lastTraceRequest = useRef(payload);
  const lastCompareRequest = useRef(payload);
  const resultModel = result?.meta.model_name ?? (result?.meta.n_layers === 36 ? "gpt2-large" : "gpt2-medium");
  const onRun = async (request = payload) => {
    if (!run.start(`Tracing ${request.model_name}`)) return;
    lastTraceRequest.current = request;
    setError(null); setLoading(true); setMobileInputOpen(false);
    try {
      run.stage("Validating inputs...");
      const v = await validateTrace(request);
      setValidation(v);
      if (!v.same_length) throw new Error("Swap prompt token length mismatch. Use a swap subject with the same tokenized length.");
      if (v.target_token_count !== 1) throw new Error("Target must encode as exactly one token. Include the leading space before your answer.");
      run.stage("Waiting for clean, corrupted, swap and restoration passes...");
      const res = await runTrace(request);
      setResult({ ...res, meta: { ...res.meta, model_name: request.model_name } });
      setTraceCache((res as any)._cache ?? null);
      persistTrace(res, request);
      setRestoredAt(null);
      setMode("gaussian");
      setComp(res.peaks.gaussian.component);
      setSelectedLayer(res.peaks.gaussian.layer);
      setSelectedToken(res.peaks.gaussian.token_pos);
      setDrawMax(res.meta.n_layers - 1); setIsDrawing(false);
    } catch (e: any) {
      setError(e?.message || "Trace failed");
    } finally {
      setLoading(false); run.finish();
    }
  };

  const runParaphraseStudy = async () => {
    if (paraLoading) return;
    setParaLoading(true); setParaError(null);
    try {
      setParaTest(await runParaphraseTest({
        model_name: modelName, subject, continuation, target,
        noise_mult: noiseMult, window: windowSize, seed,
      }));
    } catch (e: any) { setParaError(e?.message || "Paraphrase test failed"); }
    finally { setParaLoading(false); }
  };

  const runModelComparison = async (request = payload) => {
    if (!run.start("Comparing Medium + Large")) return;
    lastCompareRequest.current = request;
    setCompareLoading(true); setCompareError(null); setCompareResults(null);
    try {
      const common = request;
      run.stage("Model 1 of 2: loading and tracing GPT-2 Medium...");
      const medium = await runTrace({ ...common, model_name: "gpt2-medium" });
      run.stage("Model 2 of 2: loading and tracing GPT-2 Large...");
      const large = await runTrace({ ...common, model_name: "gpt2-large" });
      setCompareResults({ medium, large });
    } catch (e: any) { setCompareError(e?.message || "Model comparison failed"); }
    finally { setCompareLoading(false); run.finish(); }
  };

  const exportRows = (filename: string, rows: Record<string, unknown>[]) => {
    if (!rows.length) return;
    const cols = Array.from(new Set(rows.flatMap((r) => Object.keys(r))));
    const quote = (v: unknown) => `"${String(v ?? "").replaceAll('"', '""')}"`;
    const csv = [cols.map(quote).join(","), ...rows.map((r) => cols.map((c) => quote(r[c])).join(","))].join("\n");
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = filename; a.click(); URL.revokeObjectURL(a.href);
  };
  const exportJsonFile = (filename: string, data: unknown) => {
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" })); a.download = filename; a.click(); URL.revokeObjectURL(a.href);
  };

  const onReset = () => {
    setModelName("gpt2-medium");
    setSubject(DEFAULTS.subject); setContinuation(DEFAULTS.continuation); setTarget(DEFAULTS.target); setSwapSubject(DEFAULTS.swap_subject); setFoil("");
    setNoiseMult(DEFAULTS.noise_mult); setWindowSize(DEFAULTS.window); setSeed(DEFAULTS.seed);
    setSeedCount(1);
    setError(null); setResult(null); setValidation(null); setDrawMax(23); setIsDrawing(false);
    setRestoredAt(null); setTraceCache(null);
    try { window.localStorage.removeItem(STORAGE_KEY); } catch { /* ignore */ }
  };

  const onModelChange = (value: ModelName) => {
    setModelName(value); setValidation(null); setError(null);
  };

  const jumpToPeak = () => { if (!peak) return; setComp(peak.component); setSelectedLayer(peak.layer); setSelectedToken(peak.token_pos); };
  const exportJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "medical_fact_trace.json"; a.click(); URL.revokeObjectURL(a.href);
  };

  const exportHotspotsCsv = () => {
    if (!hotspots.length) return;
    exportRows(`top_hotspots_${mode}_${comp}.csv`, hotspots.map((h, i) => ({
      rank: i + 1,
      mode,
      component: comp,
      layer: h.layer,
      token_pos: h.token,
      token: tokenLabels[h.token] ?? h.token,
      restored_p: Number(h.value.toFixed(6)),
      delta_vs_base: Number(h.delta.toFixed(6)),
      recovery_pct: Number(h.recovery.toFixed(2)),
    })));
  };

  const exportHeatmapPng = async () => {
    const gd = heatmapCardRef.current?.querySelector(".js-plotly-plot") as any;
    if (!gd) { setError("Heatmap is not ready yet. Run a trace first."); return; }
    const Plotly = (window as any).Plotly;
    if (!Plotly?.toImage) { setError("Heatmap export is unavailable in this browser session."); return; }
    try {
      const url = await Plotly.toImage(gd, { format: "png", width: 1400, height: 820, scale: 2 });
      const a = document.createElement("a");
      a.href = url;
      a.download = `recovery_heatmap_${mode}_${comp}.png`;
      a.click();
    } catch {
      setError("Could not export the heatmap image. Try again after the plot finishes rendering.");
    }
  };

  // draw controls
  const stopDraw = () => { setIsDrawing(false); if (drawTimer.current) { clearInterval(drawTimer.current); drawTimer.current = null; } };
  const startDraw = () => {
    if (isDrawing) { stopDraw(); return; }
    if (drawMax >= maxLayer) setDrawMax(0);
    setIsDrawing(true);
    const tick = () => {
      setDrawMax((prev) => {
        if (prev >= maxLayer) { stopDraw(); return maxLayer; }
        return prev + 1;
      });
    };
    drawTimer.current = setInterval(tick, Math.round(180 / drawSpeed));
  };
  useEffect(() => {
    if (isDrawing) {
      if (drawTimer.current) clearInterval(drawTimer.current);
      drawTimer.current = setInterval(() => {
        setDrawMax((prev) => { if (prev >= maxLayer) { stopDraw(); return maxLayer; } return prev + 1; });
      }, Math.round(180 / drawSpeed));
    }
    return () => { if (drawTimer.current && !isDrawing) { /* noop */ } };
  }, [drawSpeed, isDrawing, maxLayer]);

  const statusLabel = loading ? "Running" : error ? "Error" : result ? "Complete" : "Idle";
  const statusClass = loading ? "bg-primary-fixed text-on-primary-fixed" : error ? "bg-error-container text-on-error-container" : result ? "bg-tertiary-fixed text-on-tertiary-fixed" : "bg-surface-high text-on-surface-variant";

  const artifacts = experimentResults?.artifacts || [];
  const studySummary = artifacts.find(a => a.model === "gpt2-medium" && a.name === "summary_main.json")?.content as { prompts?: string[] } | undefined;
  const studyPrompts = new Set(studySummary?.prompts ?? []);
  const presets = (artifacts.find(a => a.model === "gpt2-medium" && a.name === "prompts_filtered.csv")?.rows ?? [])
    .filter(row => typeof row.prompt === "string" && studyPrompts.has(row.prompt)
      && typeof row.subject === "string" && row.prompt.startsWith(row.subject)
      && typeof row.target === "string" && typeof row.swap_subject === "string")
    .map(row => ({
      prompt: String(row.prompt), subject: String(row.subject),
      continuation: String(row.prompt).slice(String(row.subject).length),
      target: String(row.target), swap: String(row.swap_subject),
    }));
  const activePreset = presets.find(p => p.prompt === presetChoice && p.subject === subject
    && p.continuation === continuation && p.target === target && p.swap === swapSubject)?.prompt ?? "";
  const selectPreset = (choice: string) => {
    setPresetChoice(choice);
    const preset = presets.find(p => p.prompt === choice);
    if (preset) {
      setSubject(preset.subject);
      setContinuation(preset.continuation);
      setTarget(preset.target);
      setSwapSubject(preset.swap);
      setValidation(null);
      setError(null);
    } else {
      subjectInput.current?.focus();
    }
  };
  const mediumConfig = artifacts.find((a) => a.model === "gpt2-medium" && a.name === "run_config.json")?.content as any;
  const largeConfig = artifacts.find((a) => a.model === "gpt2-large" && a.name === "run_config.json")?.content as any;
  const modelComparisonArtifact = artifacts.find((a) => a.model === "comparison" && a.name === "model_size_summary.json");
  const modelComparisonSummary = modelComparisonArtifact?.content as any;
  const comparisonFigures = artifacts.filter((a) => a.model === "comparison" && a.kind === "figure" && a.asset_url);
  const comparisonPromptRows = (artifacts.find((a) => a.model === "comparison" && a.name === "model_size_prompt_comparison.csv")?.rows || []) as Array<Record<string, any>>;
  const categoryOptions = Array.from(new Set(artifacts.flatMap((a) => (a.rows || []).map((row) => String(row.category || "")).filter(Boolean)))).sort();
  const pairedCount = Number(modelComparisonSummary?.run?.n_paired_prompts || 0);
  const validPromptCount = Number(modelComparisonSummary?.run?.n_medium_main_valid || mediumConfig?.n_main || 0);
  const filteredArtifacts = artifacts.filter((a) => {
    const modelOk = overviewModel === "all" || a.model === overviewModel || (overviewModel === "comparison" && a.model === "comparison");
    const exp = `${a.name} ${a.section}`.toLowerCase();
    const experimentOk = overviewExperiment === "all" || exp.includes(overviewExperiment);
    const rows = a.rows || [];
    const categoryOk = overviewCategory === "all" || !rows.length || rows.some((r) => String(r.category || "").toLowerCase() === overviewCategory.toLowerCase());
    const componentOk = overviewComponent === "all" || !rows.length || rows.some((r) => String(r.component || "").toLowerCase().includes(overviewComponent));
    return modelOk && experimentOk && categoryOk && componentOk;
  });
  const uniqueCategories = new Set(artifacts.flatMap((a) => (a.rows || []).map((r) => String(r.category || "")).filter(Boolean)));
  const romeRows = (romeResults?.records || []).filter((r) => (romeModelFilter === "all" || r.model === romeModelFilter) && (romeConditionFilter === "all" || r.layer_condition === romeConditionFilter));
  const romeFacts = new Set(romeRows.map((r) => r.fact_id));
  const [workspace, setWorkspace] = useState("Trace a fact");
  const [research, setResearch] = useState("Advanced experiments");
  useEffect(() => {
    const view = new URLSearchParams(window.location.search).get("view");
    const views: Record<string, string> = { trace: "Trace a fact", compare: "Compare models", edit: "Edit a fact", research: "Saved research" };
    if (view && views[view]) setWorkspace(views[view]);
  }, []);

  return (
    <main className="min-h-screen bg-surface text-on-surface">
      <div className="max-w-[1680px] mx-auto px-3 sm:px-4 md:px-6 py-4 md:py-6">
        <div className="mb-4"><Link href="/" className="text-sm text-primary font-medium hover:underline">Project overview</Link></div>
        <header className="flex flex-wrap items-center justify-between gap-3 mb-4 md:mb-5">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-xl bg-primary-fixed text-on-primary-fixed flex items-center justify-center font-bold">MF</div>
            <div>
              <h1 className="text-lg sm:text-xl md:text-2xl font-semibold tracking-tight">Medical Fact Tracer</h1>
              <p className="text-xs sm:text-sm text-on-surface-variant">Causal tracing for GPT-2 Medium and Large</p>
            </div>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <span className={`px-3 py-1 rounded-full text-xs font-semibold ${statusClass}`}>{statusLabel}</span>
            {traceCache === "hit" && <span className="px-3 py-1 rounded-full text-xs font-semibold bg-tertiary-fixed text-on-tertiary-fixed" title="This result came from the backend trace cache, so it loaded instantly.">Cached run</span>}
            <span className="px-3 py-1 rounded-full text-xs font-semibold bg-surface-high text-on-surface-variant">{backend?.ok ? `Device: ${backend.device}` : "Backend: not connected"}</span>
            <button suppressHydrationWarning className={`chip ${showGuide ? "chip-active" : "chip-inactive"}`} aria-pressed={showGuide} onClick={() => setShowGuide((s) => !s)}>{showGuide ? "Hide guide" : "How it works"}</button>
          </div>
        </header>

        {showGuide && <GuidePanel onClose={() => setShowGuide(false)} />}

        <nav aria-label="Experiments" className="workspace-nav">
          {(["Trace a fact", "Compare models", "Edit a fact", "Saved research"] as const).map(name =>
            <button key={name} aria-pressed={workspace === name} onClick={() => setWorkspace(name)}>{name}</button>
          )}
        </nav>
        {workspace === "Saved research" && <nav aria-label="Saved research sections" className="flex flex-wrap gap-2 mb-4">
          {(["Advanced experiments", "Notebook results", "Extra statistics", "ROME edits", "Run details"] as const).map(name =>
            <button key={name} className={`chip ${research === name ? "chip-active" : "chip-inactive"}`} aria-pressed={research === name} onClick={() => setResearch(name)}>{name}</button>
          )}
        </nav>}
        <div className={workspace === "Saved research" ? "hidden" : "grid grid-cols-1 lg:grid-cols-12 gap-4 md:gap-5 items-start"}>
          {/* LEFT */}
          <aside id="fact-input" className="lg:col-span-4 xl:col-span-3 card p-4 md:p-5 flex flex-col gap-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-semibold text-lg">Your prompt</h2>
              <div className="flex items-center gap-2">

                <button suppressHydrationWarning className="lg:hidden chip chip-inactive !px-2 !py-1 text-xs" onClick={() => setMobileInputOpen((v) => !v)}>{mobileInputOpen ? "Hide" : "Edit"}</button>
              </div>
            </div>

            <div className={`${mobileInputOpen ? "block" : "hidden lg:block"} space-y-3`}>
              {workspace !== "Compare models" && <Field label="GPT-2 model" hint="Switching models loads the selected weights into the backend.">
                <select className="input mt-1" value={modelName} onChange={(e) => onModelChange(e.target.value as ModelName)} disabled={run.busy}>
                  <option value="gpt2-medium">GPT-2 Medium (24 layers)</option>
                  <option value="gpt2-large">GPT-2 Large (36 layers)</option>
                </select>
              </Field>}
              <div className="flex items-end gap-2">
                <label className="label flex-1 min-w-0">
                  Study fact
                  <select className="input mt-1" value={activePreset} disabled={run.busy}
                    onChange={e => selectPreset(e.target.value)}>
                    <option value="">Custom prompt</option>
                    {presets.map(p => <option key={p.prompt} value={p.prompt}>{p.prompt}{p.target}</option>)}
                  </select>
                </label>
                <button className="btn-secondary shrink-0" disabled={run.busy}
                  onClick={() => selectPreset("")}>Write my own</button>
              </div>
              <p className="muted text-xs">{presets.length
                ? `${presets.length} facts from the Medium study. Choose one to fill the fields, or type below. All fields remain editable.`
                : "Type your prompt below. Study presets become available when the notebook bundle loads."}</p>
              <Field label="Subject (medical entity)"><input ref={subjectInput} suppressHydrationWarning className="input mt-1" value={subject} onChange={(e) => setSubject(e.target.value)} /></Field>
              <Field label="Continuation"><input suppressHydrationWarning className="input mt-1" value={continuation} onChange={(e) => setContinuation(e.target.value)} /></Field>
              <Field label="Target token (expected answer)" hint="The token whose probability the trace follows."><input suppressHydrationWarning className="input mt-1 font-mono" value={target} onChange={(e) => setTarget(e.target.value)} /></Field>
              {workspace !== "Edit a fact" && <Field label="Swap subject (control)" hint="Must be same category and same token length as Subject"><input suppressHydrationWarning className={`input mt-1 ${tokenMismatch ? "!border-error !bg-error-container/20" : ""}`} value={swapSubject} onChange={(e) => setSwapSubject(e.target.value)} /></Field>}
            </div>

            {workspace !== "Edit a fact" && <div className={`rounded-lg p-3 text-sm ${tokenMismatch ? "bg-error-container text-on-error-container" : "bg-primary-fixed/50 text-on-primary-fixed"}`}>
              {validation ? (<>Subject tokens: <span className="font-mono font-semibold">{validation.subject_token_count}</span><MetricHelp label="Token count" /> | Swap tokens: <span className="font-mono font-semibold">{validation.swap_subject_token_count}</span><MetricHelp label="Token count" /> · {validation.same_length ? "Same length ✅" : "Token length mismatch — swap tracing requires equal tokenized length."}</>) : "Checking token lengths…"}
            </div>}

            {error && <div className="rounded-lg bg-error-container text-on-error-container p-3 text-sm border border-error/20"><div role="alert"><div className="font-semibold mb-1">Error</div>{error}</div><button className="btn-secondary mt-2" disabled={run.busy} onClick={() => onRun(lastTraceRequest.current)}>Retry last trace</button></div>}

            <div className="flex flex-col gap-2">
              {workspace === "Trace a fact" && <button suppressHydrationWarning className="btn-primary" onClick={() => onRun()} disabled={run.busy || !canRun}>{loading ? "Running trace…" : "Run tracing"}</button>}
              <button suppressHydrationWarning className="btn-secondary" onClick={onReset} disabled={run.busy}>Reset defaults</button>
            </div>
            

            <div className="rounded-lg bg-surface-low p-3">
              <p className="text-xs uppercase tracking-wide text-on-surface-variant mb-2">Live prompt preview</p>
              <p className="text-sm leading-relaxed"><span className="px-1.5 py-0.5 rounded bg-primary-fixed text-on-primary-fixed font-medium">{subject || "[subject]"}</span><span>{continuation}</span><span className="ml-1 px-1.5 py-0.5 rounded bg-tertiary-fixed text-on-tertiary-fixed font-mono">{target || "[target]"}</span></p>
            </div>

            {workspace !== "Edit a fact" && <details className="rounded-lg bg-surface-low p-3">
              <summary className="cursor-pointer font-medium text-sm select-none">Advanced settings</summary>
              <div className="mt-3 space-y-3">
                <Range label="NOISE_MULT" value={noiseMult.toFixed(1)} min={0.5} max={8} step={0.5} onChange={(v) => setNoiseMult(v)} />
                <Range label="WINDOW" value={String(windowSize)} min={0} max={5} step={1} onChange={(v) => setWindowSize(v)} />
                <Range label="Seed" value={String(seed)} min={0} max={9} step={1} onChange={(v) => setSeed(v)} />
                <Range label="Seeds to average" value={String(seedCount)} min={1} max={5} step={1} onChange={(v) => setSeedCount(v)} />
                <p className="muted text-xs">Averaging more seeds reduces noise but multiplies runtime (each seed is a full trace).</p>
                <label className="label block">Foil token (logit difference)
                  <input className="input mt-1 font-mono" value={foil} placeholder="blank = automatic" onChange={(e) => setFoil(e.target.value)} />
                  <span className="muted text-xs">A single competing answer, with its leading space (for example &quot; kidney&quot;). Blank picks the strongest non-target prediction on the swap prompt. Used only for the Metric check panel.</span>
                </label>
              </div>
            </details>}

          </aside>

          {workspace === "Compare models" && <div className="lg:col-span-8 xl:col-span-9 min-w-0">
        {modelComparisonSummary ? (
          <SavedComparisonPanel summary={modelComparisonSummary} figures={comparisonFigures} rows={comparisonPromptRows} onExportCsv={exportRows} />
        ) : (
          <div className="card p-4 mb-4 text-sm text-on-surface-variant">
            <div className="font-semibold text-on-surface mb-1">Saved notebook comparison not found</div>
            Run the notebook's final packaging cell and extract <span className="font-mono">gui_experiment_results.zip</span> into the project root to show the Medium-vs-Large study results here. You can still run a live comparison below.
          </div>
        )}
        <section id="model-comparison" className="card p-4 md:p-5 mb-4" aria-label="Side-by-side model comparison">
          <div className="flex flex-wrap justify-between items-start gap-3 mb-3"><div><h2 className="font-semibold text-lg">Live comparison for your prompt</h2><p className="muted mt-1">Runs the prompt from the left panel on both models sequentially (about 1–3 minutes per model on CPU). Heatmap depth is shown as 0–100% so 24 and 36 layers align. The saved study results above cover the 22 paired notebook facts.</p></div>
            <div className="flex flex-wrap items-center gap-2"><select className="input !w-auto" value={compareMode} onChange={(e) => setCompareMode(e.target.value as TraceMode)}><option value="gaussian">Gaussian corruption</option><option value="swap">Swap control</option></select><select className="input !w-auto" value={compareComp} onChange={(e) => setCompareComp(e.target.value as Comp)}>{COMPS.map((c) => <option key={c} value={c}>{c}</option>)}</select><button className="btn-primary !py-2" onClick={() => runModelComparison()} disabled={run.busy || !canRun}>{compareLoading ? "Running both models…" : "Run Medium + Large"}</button></div>
          </div>
          {compareLoading && <p className="text-sm text-on-surface-variant mb-3">Each model is loaded and traced one at a time to limit GPU memory use. This can take several minutes.</p>}
          {compareError && <div className="rounded-lg bg-error-container text-on-error-container p-3 text-sm mb-3"><span role="alert">{compareError}</span><button className="btn-secondary mt-2" disabled={run.busy} onClick={() => runModelComparison(lastCompareRequest.current)}>Retry comparison</button></div>}
          {!compareResults && !compareLoading && !compareError && <div className="rounded-lg bg-surface-low p-4 text-sm text-on-surface-variant">
            The saved notebook comparison above shows results across the 22 study facts. Use this section to run both models live on your current prompt — each model is traced one at a time and the heatmaps are aligned by relative layer depth.
          </div>}
          {compareResults && <>
            <p className="text-sm mb-3 break-words">Completed comparison: {compareResults.medium.input.prompt} - {compareResults.medium.input.target} | noise={compareResults.medium.meta.noise_mult}, window={compareResults.medium.meta.window}, seeds={compareResults.medium.meta.seeds.join(", ")}. Changing the prompt does not change these results.</p>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mb-3"><Metric label={`Medium ${compareComp} peak depth`} value={`${fmt(gridPeak(compareResults.medium.grids[compareMode][compareComp]).layer / Math.max(1, compareResults.medium.meta.n_layers - 1) * 100, 1)}% · L${gridPeak(compareResults.medium.grids[compareMode][compareComp]).layer}`} /><Metric label={`Large ${compareComp} peak depth`} value={`${fmt(gridPeak(compareResults.large.grids[compareMode][compareComp]).layer / Math.max(1, compareResults.large.meta.n_layers - 1) * 100, 1)}% · L${gridPeak(compareResults.large.grids[compareMode][compareComp]).layer}`} /><Metric label="Medium p(clean)" value={fmt(compareResults.medium.metrics.p_clean)} /><Metric label="Large p(clean)" value={fmt(compareResults.large.metrics.p_clean)} /></div>
            <div className="grid md:grid-cols-2 gap-3">
              {([ ["GPT-2 Medium", compareResults.medium], ["GPT-2 Large", compareResults.large] ] as const).map(([label, trace]) => {
                const grid = trace.grids[compareMode][compareComp] || [];
                const depths = grid.map((_, i) => grid.length <= 1 ? 0 : i / (grid.length - 1) * 100);
                return <div key={label} className="rounded-lg bg-surface-low p-2"><h3 className="font-semibold text-sm px-2 pt-1">{label} · {trace.meta.n_layers} layers</h3><Plot data={[{ type: "heatmap", z: grid, x: trace.tokens.labels, y: depths, colorscale: [[0,"#fbfaff"],[0.5,"#c084fc"],[1,"#6b21a8"]], zmin: 0, zmax: 1, colorbar: { title: { text: "Restored p" }, len: 0.8 }, hovertemplate: "Depth %{y:.1f}%<br>Token %{x}<br>Restored p(target) %{z:.3f}<extra></extra>" }]} layout={{ autosize: true, height: 430, margin: { l: 55, r: 35, t: 20, b: 75 }, xaxis: { title: { text: "Prompt token" }, tickangle: -45 }, yaxis: { title: { text: "Relative layer depth (%)" }, autorange: "reversed", tickvals: [0,25,50,75,100] }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" }} config={{ responsive: true, displaylogo: false }} style={{ width: "100%" }} /></div>;
              })}
            </div>
            <button className="btn-secondary mt-3" onClick={() => exportJsonFile("medium_large_trace_comparison.json", { input: compareResults.medium.input, medium: compareResults.medium, large: compareResults.large })}>Export comparison JSON</button>
          </>}
        </section>

          </div>}
          <div className={workspace === "Edit a fact" ? "lg:col-span-8 xl:col-span-9 min-w-0" : "hidden"}>
            <LiveRome model_name={modelName} subject={subject} continuation={continuation} target={target}/>
          </div>
          {workspace === "Trace a fact" && <>
          <section className="lg:col-span-8 xl:col-span-9 flex flex-col gap-4 md:gap-5 min-w-0">
            {result && <><p className="rounded-lg bg-surface-low p-3 text-sm break-words">Completed trace: {resultModel} | {result.input.prompt} - {result.input.target}. Changing the prompt does not change these results.{result.top1 && <span className={`ml-2 inline-block px-2 py-0.5 rounded-full text-xs font-semibold ${result.top1.is_top1 ? "bg-primary-fixed text-on-primary-fixed" : "bg-error-container text-on-error-container"}`} title="Whether the target is the model's highest-probability next token on the clean prompt">{result.top1.is_top1 ? "Top-1 ✓" : `Not top-1 (rank ${result.top1.target_rank}, model prefers “${result.top1.top1_token.trim()}”)`}</span>}</p><SummaryBanner result={result} peak={peak} mode={mode} tokenLabels={tokenLabels} onJump={jumpToPeak} onMode={setMode} onExport={exportJson} />

            {restoredAt && (
              <div className="rounded-lg bg-tertiary-fixed/50 border border-tertiary/20 px-3 py-2 text-sm flex flex-wrap items-center justify-between gap-2">
                <span>Restored the last saved trace from this browser ({new Date(restoredAt).toLocaleString()}). Re-running the same settings is now instant thanks to the backend cache.</span>
                <button suppressHydrationWarning className="chip chip-inactive !px-2.5 !py-1 text-xs" onClick={clearSavedRun}>Clear saved trace</button>
              </div>
            )}

            <div className="card p-3 md:p-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap gap-2 items-center">
                <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1">
                  {(["gaussian", "swap"] as TraceMode[]).map((m) => (
                    <button suppressHydrationWarning key={m} aria-pressed={mode === m} className={`chip ${mode === m ? "chip-active" : "chip-inactive"} !rounded-md`} onClick={() => setMode(m)} disabled={!result && m === "swap"}>{m === "gaussian" ? "Gaussian Corruption" : "Swap Control"}</button>
                  ))}
                </div>
                <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1 flex-wrap">
                  {COMPS.map((c) => (
                    <button suppressHydrationWarning key={c} aria-pressed={comp === c} className={`chip !rounded-md font-mono text-xs ${comp === c ? "chip-active" : "chip-inactive"}`} onClick={() => setComp(c)}>{c}</button>
                  ))}
                </div>
              </div>
              <div className="flex flex-wrap gap-3 items-center">
                <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1">
                  <button suppressHydrationWarning aria-pressed={viewMode === "focus"} title="One large heatmap plus the detail inspector" className={`chip !rounded-md text-sm ${viewMode === "focus" ? "chip-active" : "chip-inactive"}`} onClick={() => setViewMode("focus")}>Single</button>
                  <button suppressHydrationWarning aria-pressed={viewMode === "all"} title="All three components side by side" className={`chip !rounded-md text-sm ${viewMode === "all" ? "chip-active" : "chip-inactive"}`} onClick={() => setViewMode("all")}>All components</button>
                  <button suppressHydrationWarning aria-pressed={viewMode === "compare"} title="Gaussian corruption beside the swap control" className={`chip !rounded-md text-sm ${viewMode === "compare" ? "chip-active" : "chip-inactive"}`} onClick={() => setViewMode("compare")}>Gaussian vs swap</button>
                </div>
                <label className="inline-flex items-center gap-2 text-sm select-none cursor-pointer"><input suppressHydrationWarning type="checkbox" checked={highlightTop5} onChange={(e) => setHighlightTop5(e.target.checked)} /> <span>Highlight top 5% change</span></label>
              </div>
            </div>

            </>}
            {!result ? (
              <EmptyState />
            ) : (
              <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 md:gap-5 min-w-0">
                <div ref={heatmapCardRef} className={`card p-4 min-w-0 ${viewMode === "focus" ? "xl:col-span-8" : "xl:col-span-12"}`}>
                  <div className="flex items-start justify-between gap-2 flex-wrap mb-3">
                    <div>
                      <h3 className="font-semibold">Causal Recovery Heatmap</h3>
                      <p className="text-xs text-on-surface-variant mt-0.5">Darker = restoring that layer/token recovers more of the target probability. Click any cell to inspect it.</p>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-mono text-on-surface-variant">{viewMode === "compare" ? "gaussian vs swap" : mode} · {viewMode === "all" ? "all components" : comp}</span>
                      <button suppressHydrationWarning className="chip chip-inactive !px-2.5 !py-1 text-xs" onClick={jumpToPeak}>Jump to peak</button>
                    </div>
                  </div>

                  <details className="mb-3 rounded-lg bg-surface-low border border-outline-variant/20">
                    <summary className="cursor-pointer select-none px-2.5 py-1.5 text-xs font-medium text-on-surface-variant">Animate layer reveal</summary>
                    <div className="p-2 pt-0 flex flex-wrap items-center gap-2 justify-between">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <button suppressHydrationWarning className={`chip !px-2.5 !py-1 text-xs ${isDrawing ? "chip-active" : "chip-inactive"}`} onClick={startDraw}>{isDrawing ? "Pause Draw" : drawMax < maxLayer ? "Resume Draw" : "Draw Layers"}</button>
                        <button suppressHydrationWarning className="chip chip-inactive !px-2.5 !py-1 text-xs" onClick={() => { stopDraw(); setDrawMax(maxLayer); }}>Show All</button>
                        <span className="text-xs text-on-surface-variant font-mono ml-1">L0–{drawMax}</span>
                      </div>
                      <div className="flex items-center gap-1">
                        <span className="text-xs text-on-surface-variant mr-1">Speed</span>
                        {[0.5, 1, 2].map((s) => <button suppressHydrationWarning key={s} className={`chip !px-2 !py-1 text-xs ${drawSpeed === s ? "chip-active" : "chip-inactive"}`} onClick={() => setDrawSpeed(s)}>{s}x</button>)}
                      </div>
                      <input suppressHydrationWarning className="w-full sm:w-48" type="range" min={0} max={maxLayer} value={drawMax} onChange={(e) => { stopDraw(); setDrawMax(parseInt(e.target.value, 10)); }} />
                    </div>
                  </details>

                  <div className="relative overflow-hidden rounded-lg bg-surface-low border border-outline-variant/20">
                      {!result ? (
                        <div className="h-[420px] flex items-center justify-center text-on-surface-variant">Run tracing to compute heatmaps</div>
                      ) : viewMode === "focus" ? (
                        <Heatmap grid={activeGrid || []} tokenLabels={tokenLabels} selectedLayer={selectedLayer} selectedToken={selectedToken} peak={peak} comp={comp} highlightTop5={highlightTop5} onSelect={(l, t) => { setSelectedLayer(l); setSelectedToken(t); }} />
                      ) : viewMode === "compare" ? (
                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 p-2">
                          {(["gaussian", "swap"] as TraceMode[]).map((m) => (
                            <div key={m} className={`rounded-lg bg-surface-lowest/70 p-2 border ${mode === m ? "border-primary/30" : "border-transparent"}`}>
                              <div className="flex items-center justify-between mb-1">
                                <span className="font-mono text-xs font-semibold">{m === "gaussian" ? "Gaussian corruption" : "Subject swap"}</span>
                                <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-surface-high text-on-surface-variant">{m === "gaussian" ? `p_corrupt ${fmt(result.metrics.p_corrupt)}` : `p_swap ${fmt(result.metrics.p_swap)}`}</span>
                              </div>
                              <Heatmap
                                grid={(result.grids[m][comp] || []).map((row, l) => l <= drawMax ? row : row.map(() => 0))}
                                tokenLabels={tokenLabels}
                                selectedLayer={selectedLayer}
                                selectedToken={selectedToken}
                                peak={result.peaks[m]}
                                comp={comp}
                                small
                                highlightTop5={highlightTop5}
                                onSelect={(l, t) => { setSelectedLayer(l); setSelectedToken(t); }}
                              />
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4 p-2">
                          {COMPS.map((c) => (
                            <div key={c} className={`rounded-lg bg-surface-lowest/70 p-2 border ${comp === c ? "border-primary/30" : "border-transparent"}`}>
                              <div className="flex items-center justify-between mb-1"><span className="font-mono text-xs font-semibold">{c}</span>{peak && peak.component === c && <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-secondary-fixed text-on-secondary-fixed">Peak</span>}</div>
                              <Heatmap grid={(result.grids[mode][c] || []).map((row, l) => l <= drawMax ? row : row.map(() => 0))} tokenLabels={tokenLabels} selectedLayer={selectedLayer} selectedToken={selectedToken} peak={peak} comp={c} small highlightTop5={highlightTop5} onSelect={(l, t) => { setComp(c); setSelectedLayer(l); setSelectedToken(t); }} />
                            </div>
                          ))}
                        </div>
                      )}
                  </div>

                  <div className="mt-3">
                    <div className="flex justify-between text-xs text-on-surface-variant font-mono"><span>0.0</span><span>Darker = stronger recovery</span><span>1.0</span></div>
                    <div className="h-2 mt-1 rounded-full bg-gradient-to-r from-[#fbfaff] via-[#c084fc] to-[#6b21a8]" />
                  </div>

                  <LayerScrubber scores={layerScores} selected={selectedLayer} peakLayer={peak?.layer ?? null} onSelect={setSelectedLayer} maxLayer={maxLayer} />
                </div>

                {viewMode === "focus" && (
                  <div className="xl:col-span-4 card p-4">
                    <div className="flex items-center justify-between mb-3"><h3 className="font-semibold">Detail Inspector</h3><span className="text-xs px-2 py-1 rounded-full bg-secondary-fixed text-on-secondary-fixed">{selected ? `Rank #${selected.rank} of ${selected.total}` : "No selection"}{selected && <MetricHelp label="Cell rank" text="Rank by restored probability among all layer–token cells for this component and corruption mode. Rank 1 is highest. It is a descriptive ranking, not statistical significance." />}</span></div>
                    {result && selected ? (
                      <div className="space-y-3">
                        <div className="rounded-lg bg-surface-low p-3">
                          <div className="text-xs font-mono text-on-surface-variant">{comp}</div>
                          <div className="font-mono font-semibold mt-1">Layer {selectedLayer}<MetricHelp label="Layer" /> · Token '{tokenLabels[selectedToken] ?? selectedToken}' (pos {selectedToken})<MetricHelp label="Token position" text="Zero-based position in the model's tokenised prompt, including BOS at position 0. Tokens can be words or word fragments. This is the position whose clean activation is restored." /></div>
                        </div>
                        <div className="grid grid-cols-2 gap-2">
                          <Metric label="Restored p(target)" value={fmt(selected.restored_p)} />
                          <Metric label={`Delta vs ${mode === "gaussian" ? "corrupt" : "swap"}`} value={`${selected.delta_vs_corrupt >= 0 ? "+" : ""}${fmt(selected.delta_vs_corrupt)}`} />
                          <Metric label="Delta vs clean" value={`${selected.delta_vs_clean >= 0 ? "+" : ""}${fmt(selected.delta_vs_clean)}`} />
                          <Metric label="Recovery" value={pct(selected.recovery_pct)} />
                        </div>
                        <div className="rounded-lg bg-primary-fixed/40 p-3 border border-primary/10">
                          <div className="text-xs font-semibold text-on-primary-fixed mb-1">Why this matters</div>
                          <p className="text-sm">Restoring this location recovers {pct(selected.recovery_pct)} of the clean-vs-{mode === "gaussian" ? "corrupted" : "swap"} target probability gap.</p>
                        </div>
                        <div className="rounded-lg bg-surface-low p-3">
                          <div className="text-xs text-on-surface-variant mb-1">Prompt context</div>
                          <p className="font-mono text-xs leading-relaxed break-words">{tokenLabels.map((tok, i) => <span key={i} className={`px-1 py-0.5 rounded mr-0.5 inline-block ${i === selectedToken ? "bg-secondary-fixed text-on-secondary-fixed font-semibold" : ""}`}>{tok}</span>)}</p>
                        </div>
                        <div className="rounded-lg bg-surface-low p-3 text-sm">
                          <div className="flex justify-between"><span>Same location in other mode</span><span className="font-mono">{fmt(result.grids[mode === "gaussian" ? "swap" : "gaussian"][comp]?.[selectedLayer]?.[selectedToken])}<MetricHelp label="Other-mode probability" text="Restored target probability at this same layer, token and component using the other corruption method. Different baselines mean equal probabilities need not represent equal recovery fractions." /></span></div>
                        </div>
                        {seedSpread && (
                          <div className="rounded-lg bg-surface-low p-3 text-sm">
                            <div className="flex justify-between"><span>Across {seedSpread.n} seeds<MetricHelp label="Seeds" /></span><span className="font-mono">{fmt(seedSpread.min)} – {fmt(seedSpread.max)}<MetricHelp label="Seed range" text="Smallest and largest restored probabilities at this selected cell across the noise seeds. This range is not a confidence interval." /></span></div>
                            <div className="text-xs text-on-surface-variant mt-1">Displayed cell is the seed mean ({fmt(seedSpread.mean)})<MetricHelp label="Seed mean" text="Arithmetic mean of restored target probability at this cell across the noise seeds. This is the value shown in the Gaussian heatmap." />.</div>
                          </div>
                        )}
                      </div>
                    ) : <div className="text-sm text-on-surface-variant">Run a trace and select a cell to inspect details.</div>}
                  </div>
                )}
              </div>
            )}
            {result && (
              <HotspotsPanel
                hotspots={hotspots}
                tokenLabels={tokenLabels}
                comp={comp}
                mode={mode}
                selectedLayer={selectedLayer}
                selectedToken={selectedToken}
                onSelect={(l, t) => { setSelectedLayer(l); setSelectedToken(t); }}
                onExportCsv={exportHotspotsCsv}
                onExportPng={exportHeatmapPng}
              />
            )}
            {result && (
              <div className="grid gap-4 md:gap-5 xl:grid-cols-2 min-w-0">
                <div className="card p-4 min-w-0">
                  <h3 className="font-semibold">Decision point (logit lens)</h3>
                  <p className="text-xs text-on-surface-variant mt-0.5 mb-2">
                    p(target) read from the residual stream after each layer on a clean pass — no corruption.
                    Point 0 is the token embedding; the last point is the model's actual prediction.
                    Answers "when does the model commit to the answer?"
                  </p>
                  {result.lens?.p_target_by_layer?.length ? (
                    <>
                      <div className="rounded-lg bg-surface-low border border-outline-variant/20 p-2">
                        <Plot
                          data={[
                            { type: "scatter", mode: "lines+markers", x: result.lens.p_target_by_layer.map((_, i) => i), y: result.lens.p_target_by_layer, line: { color: "#7c3aed", width: 2 }, marker: { size: 4 }, hovertemplate: "Readout %{x} (0 = embeddings)<br>p(target) = %{y:.4f}<extra></extra>", name: "p(target)" },
                            { type: "scatter", mode: "lines", x: [0, result.lens.p_target_by_layer.length - 1], y: [result.metrics.p_clean, result.metrics.p_clean], line: { color: "#16a34a", dash: "dot", width: 1 }, name: "p_clean", hoverinfo: "skip" },
                            { type: "scatter", mode: "lines", x: [0, result.lens.p_target_by_layer.length - 1], y: [result.metrics.p_corrupt, result.metrics.p_corrupt], line: { color: "#dc2626", dash: "dot", width: 1 }, name: "p_corrupt", hoverinfo: "skip" },
                          ]}
                          layout={{ autosize: true, height: 260, margin: { l: 55, r: 16, t: 12, b: 46 }, xaxis: { title: { text: "Residual stream readout (0 = embeddings)" }, dtick: 2 }, yaxis: { title: { text: "p(target)" }, range: [0, Math.min(1, result.metrics.p_clean * 1.15 + 0.05)] }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", showlegend: true, legend: { orientation: "h", y: -0.28 } }}
                          config={{ responsive: true, displaylogo: false }}
                          style={{ width: "100%" }}
                        />
                      </div>
                      <p className="text-xs text-on-surface-variant mt-2">
                        The lens first crosses the corrupted baseline around{" "}
                        <span className="font-mono font-semibold">readout {lensDecisionLayer}<MetricHelp label="Lens threshold crossing" text="First logit-lens entry above the corrupted target probability. Entry 0 reads embeddings; entry i reads the residual after layer i−1. This is a readout threshold, not proof of where the model decides or stores the fact. If no entry crosses, the final entry is shown." /></span>
                        {" "}— layers before that cannot have decided the answer yet.
                      </p>
                    </>
                  ) : (
                    <p className="text-sm text-on-surface-variant">Run a new trace to compute the lens (older saved results predate it).</p>
                  )}
                </div>

                <div className="card p-4 min-w-0">
                  <h3 className="font-semibold">Dependence under paired ablation</h3>
                  <p className="text-xs text-on-surface-variant mt-0.5 mb-2">
                    Restoration measures recovery under a patch. This view asks how much of the clean→corrupt
                    gap reappears when the clean activation at the <em>subject positions</em> is swapped for its corrupted
                    counterpart (seed {result.ablation_seed ?? 0}). Higher values indicate greater dependence under this replacement.
                  </p>
                  {necessityCurves ? (
                    <>
                      <div className="rounded-lg bg-surface-low border border-outline-variant/20 p-2">
                        <Plot
                          data={necessityCurves.map((c) => ({
                            type: "scatter", mode: "lines",
                            x: c.y.map((_, l) => l), y: c.y,
                            name: COMP_SHORT[c.comp],
                            line: { width: 2, color: c.comp === "hook_resid_pre" ? "#7c3aed" : c.comp === "hook_mlp_out" ? "#0d9488" : "#ea580c" },
                            hovertemplate: `Layer %{x}<br>${COMP_SHORT[c.comp]}: %{y:.1f}% of gap<extra></extra>`,
                          }))}
                          layout={{ autosize: true, height: 260, margin: { l: 55, r: 16, t: 12, b: 46 }, xaxis: { title: { text: "Layer" }, dtick: 2 }, yaxis: { title: { text: "% of gap lost" }, ticksuffix: "%" }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", showlegend: true, legend: { orientation: "h", y: -0.28 } }}
                          config={{ responsive: true, displaylogo: false }}
                          style={{ width: "100%" }}
                        />
                      </div>
                      <p className="text-xs text-on-surface-variant mt-2">
                        Compare these curves with restoration to identify candidate locations for further tests.
                        Neither intervention establishes a unique storage site or a safe edit target; editing needs
                        separate paraphrase-transfer and unrelated-prompt checks.
                      </p>
                    </>
                  ) : (
                    <p className="text-sm text-on-surface-variant">Run a new trace to compute ablation curves (older saved results predate them).</p>
                  )}
                </div>

                <div className="card p-4 min-w-0 xl:col-span-2">
                  <h3 className="font-semibold">Attention-path dependence</h3>
                  <p className="text-xs text-on-surface-variant mt-0.5 mb-2">
                    At each layer the final-position query is blocked from attending to the subject tokens (pre-softmax
                    scores cut, remaining keys renormalise). The dashed line measures the effect of blocking that
                    path; the solid line repeats MLP ablation using seed {result.ablation_seed ?? 0}.
                    These interventions test different dependencies and do not uniquely separate storage from transport.
                  </p>
                  {knockoutCurves ? (
                    <div className="rounded-lg bg-surface-low border border-outline-variant/20 p-2">
                      <Plot
                        data={[
                          { type: "scatter", mode: "lines", x: knockoutCurves.knockout.map((_, l) => l), y: knockoutCurves.knockout, name: "attention knockout", line: { width: 2, color: "#3525cd", dash: "dash" }, hovertemplate: "Layer %{x}<br>knockout: %{y:.1f}% of gap lost<extra></extra>" },
                          ...(knockoutCurves.mlpStorage ? [{ type: "scatter", mode: "lines", x: knockoutCurves.mlpStorage.map((_, l) => l), y: knockoutCurves.mlpStorage, name: "MLP ablation", line: { width: 2, color: "#0d9488" }, hovertemplate: "Layer %{x}<br>MLP ablation: %{y:.1f}% of gap lost<extra></extra>" }] : []),
                        ]}
                        layout={{ autosize: true, height: 280, margin: { l: 55, r: 16, t: 12, b: 46 }, xaxis: { title: { text: "Layer" }, dtick: 2 }, yaxis: { title: { text: "% of gap lost" }, ticksuffix: "%", rangemode: "tozero" }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", showlegend: true, legend: { orientation: "h", y: -0.28 } }}
                        config={{ responsive: true, displaylogo: false }}
                        style={{ width: "100%" }}
                      />
                    </div>
                  ) : (
                    <p className="text-sm text-on-surface-variant">Run a new trace to compute the knockout curve (older saved results predate it).</p>
                  )}
                </div>

                <MetricCheck result={result} />

                {result.heads && <HeadsPanel heads={result.heads} seed={result.ablation_seed ?? 0} />}

                <div className="card p-4 min-w-0 xl:col-span-2">
                  <div className="flex flex-wrap items-start justify-between gap-3 mb-2">
                    <div>
                      <h3 className="font-semibold">Paraphrase circuit test</h3>
                      <p className="text-xs text-on-surface-variant mt-0.5 max-w-3xl">
                        Does the localization survive rewording? Traces the fact plus two heuristic template
                        paraphrases (Gaussian only, same seed and noise) and compares peak layers and top-5 layer
                        overlap (Jaccard) per component. Roughly 1 minute per variant on CPU.
                      </p>
                    </div>
                    <button suppressHydrationWarning className="btn-secondary !py-1.5 !px-3 text-sm" onClick={runParaphraseStudy} disabled={paraLoading || loading}>
                      {paraLoading ? "Tracing paraphrases…" : paraTest ? "Re-run test" : "Run paraphrase test"}
                    </button>
                  </div>
                  {paraError && <div className="rounded-lg bg-error-container text-on-error-container p-3 text-sm mb-3">{paraError}</div>}
                  {paraLoading && <p className="text-sm text-on-surface-variant mb-3">Running Gaussian tracing on the original plus two paraphrases…</p>}
                  {paraTest && !paraLoading && (
                    <>
                      <div className="overflow-x-auto rounded-lg border border-outline-variant/30 mb-3">
                        <table className="w-full text-sm text-left">
                          <thead className="bg-surface-low text-xs uppercase text-on-surface-variant">
                            <tr>
                              <th className="px-3 py-2">Variant</th>
                              <th className="px-3 py-2 text-right">p(clean)</th>
                              <th className="px-3 py-2 text-right">p(corrupt)</th>
                              <th className="px-3 py-2 text-right">Peak resid_pre</th>
                              <th className="px-3 py-2 text-right">Peak mlp_out</th>
                              <th className="px-3 py-2 text-right">Peak attn_out</th>
                            </tr>
                          </thead>
                          <tbody>
                            {paraTest.variants.map((v, i) => (
                              <tr key={i} className="border-t border-outline-variant/20">
                                <td className="px-3 py-2 max-w-[280px] truncate" title={v.prompt}>{i === 0 ? "Original: " : "Paraphrase: "}{v.continuation}</td>
                                <td className="px-3 py-2 font-mono text-right">{fmt(v.p_clean)}<MetricHelp label="p_clean" /></td>
                                <td className="px-3 py-2 font-mono text-right">{fmt(v.p_corrupt)}<MetricHelp label="p_corrupt" /></td>
                                {COMPS.map((c) => (
                                  <td key={c} className="px-3 py-2 font-mono text-right">L{v.peak[c]?.layer ?? "—"}<MetricHelp label="Layer" /></td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {COMPS.map((c) => {
                          const cmp = paraTest.comparison[c];
                          const good = cmp.mean_jaccard >= 0.6;
                          return (
                            <span key={c} className={`px-2.5 py-1 rounded-full text-xs font-semibold ${good ? "bg-tertiary-fixed text-on-tertiary-fixed" : "bg-secondary-fixed text-on-secondary-fixed"}`} title={`Top-5 layer overlap vs original across paraphrases: ${cmp.top5_layers.map((s) => "[" + s.join(",") + "]").join(" vs ")}`}>
                              {COMP_SHORT[c]}: Jaccard {cmp.mean_jaccard.toFixed(2)}<MetricHelp label="Jaccard overlap" text="Mean top-five-layer intersection divided by union, comparing each rewrite with the original. 1 means identical sets; 0 means no shared layers. It measures overlap for these rewrites, not proof that the circuit is wording-independent." /> · peaks L{cmp.peak_layers.join(" / L")}<MetricHelp label="Layer" />
                            </span>
                          );
                        })}
                      </div>
                      <p className="text-xs text-on-surface-variant mt-2">
                        High Jaccard (≥ 0.6) means the circuit is largely wording-independent — a point in favour of the
                        memo's confidence claim. Low Jaccard means the localization is prompt-specific; report it as a
                        limitation. Paraphrases are heuristic templates, not validated rewrites.
                      </p>
                    </>
                  )}
                  {!paraTest && !paraLoading && !paraError && (
                    <p className="text-sm text-on-surface-variant">Not run yet for this fact. The test traces two rephrased versions of the current continuation and compares where the peak lands.</p>
                  )}
                </div>
              </div>
            )}
          </section></>}
        </div>

        {workspace === "Saved research" && <>
          {research === "Advanced experiments" && <AdvancedResearch />}
          {research === "Extra statistics" && <ExtraStats />}
          {research === "ROME edits" &&
        <section className="card p-4 md:p-6 mt-5" aria-labelledby="rome-results-title">
          <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
            <div>
              <h2 id="rome-results-title" className="text-lg md:text-xl font-semibold">Multi-fact ROME-style edit results</h2>
              <p className="muted mt-1 max-w-3xl">Compares tracing-selected, middle, and random edit layers across GPT-2 Medium and Large. Positive gains mean the counterfactual target became more probable; held-out gain measures transfer to other phrasings.</p>
            </div>
            <button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={refreshRomeResults} disabled={romeResultsLoading}>
              {romeResultsLoading ? "Loading…" : "Refresh results"}
            </button>
          </div>

          {romeResultsError ? (
            <div className="rounded-lg bg-error-container text-on-error-container p-3 text-sm">{romeResultsError}</div>
          ) : romeResultsLoading && !romeResults ? (
            <p className="text-sm text-on-surface-variant">Loading saved ROME results…</p>
          ) : !romeResults?.available ? (
            <div className="rounded-lg bg-surface-low p-4 text-sm text-on-surface-variant">
              {romeResults?.message || "ROME results are not available yet."} The GUI does not run the edit study; it displays the CSV produced by the notebook.
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
                <div className="text-xs text-on-surface-variant">{romeResults.n_records} edits · {romeFacts.size} distinct facts · source: <span className="font-mono">{romeResults.source}</span></div>
                <div className="flex gap-2"><select className="input !w-auto" value={romeModelFilter} onChange={(e) => setRomeModelFilter(e.target.value)}><option value="all">Both models</option><option value="gpt2-medium">GPT-2 Medium</option><option value="gpt2-large">GPT-2 Large</option></select><select className="input !w-auto" value={romeConditionFilter} onChange={(e) => setRomeConditionFilter(e.target.value)}><option value="all">All layer choices</option><option value="tracing_selected">Tracing selected</option><option value="middle">Middle</option><option value="random">Random</option></select><button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={() => exportRows("rome_filtered_results.csv", romeRows as unknown as Record<string, unknown>[])}>Export ROME CSV</button></div>
              </div>
              <div className="rounded-lg border border-outline-variant/30 bg-tertiary-fixed/40 p-3 text-sm mb-4"><strong>Small exploratory sample:</strong> results cover {romeFacts.size} distinct facts. Treat patterns as descriptive; this sample is too small for broad claims about ROME or model-size effects.</div>
              <p className="text-xs text-on-surface-variant mb-2">Circle = tracing-selected layer; diamond = middle layer; square = random layer. Hover for held-out paraphrase gain. Zero locality values sit at the plot’s small positive floor so the logarithmic axis can display them.</p>
              <div className="rounded-lg bg-surface-low overflow-hidden mb-5">
                <Plot
                  data={(["gpt2-medium", "gpt2-large"] as const).map((model) => ({
                    type: "scatter" as const, mode: "markers" as const,
                    name: model === "gpt2-medium" ? "GPT-2 Medium" : "GPT-2 Large",
                    x: romeRows.filter((r) => r.model === model).map((r) => Math.max(1e-7, r.locality_kl ?? 0)),
                    y: romeRows.filter((r) => r.model === model).map((r) => r.target_gain_edit_prompt ?? 0),
                    text: romeRows.filter((r) => r.model === model).map((r) => `${r.fact_id} · ${r.layer_condition}`),
                    customdata: romeRows.filter((r) => r.model === model).map((r) => [r.mean_heldout_paraphrase_gain, r.locality_kl, r.layer]),
                    marker: { color: model === "gpt2-medium" ? "#7c3aed" : "#ea580c", size: 12, symbol: romeRows.filter((r) => r.model === model).map((r) => r.layer_condition === "tracing_selected" ? "circle" : r.layer_condition === "middle" ? "diamond" : "square"), line: { color: "white", width: 1 } },
                    hovertemplate: "%{text}<br>target gain %{y:.4f}<br>locality KL %{customdata[1]:.5g}<br>held-out paraphrase gain %{customdata[0]:.4f}<br>layer %{customdata[2]}<extra>%{fullData.name}</extra>",
                  }))}
                  layout={{
                    autosize: true, height: 390,
                    title: { text: "ROME edit gain vs locality cost (each point is one edit)" },
                    xaxis: { title: { text: "Locality KL divergence (log scale)" }, type: "log" },
                    yaxis: { title: { text: "Counterfactual target probability gain" }, zeroline: true },
                    margin: { l: 70, r: 20, t: 60, b: 65 },
                    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
                    legend: { orientation: "h", y: -0.25 },
                  }}
                  config={{ responsive: true, displaylogo: false }}
                  style={{ width: "100%" }}
                />
              </div>

              <div className="overflow-x-auto rounded-lg border border-outline-variant/30">
                <table className="w-full text-sm text-left">
                  <thead className="bg-surface-low text-xs uppercase text-on-surface-variant">
                    <tr><th className="px-3 py-2">Model</th><th className="px-3 py-2">Fact</th><th className="px-3 py-2">Layer choice</th><th className="px-3 py-2">Layer</th><th className="px-3 py-2">Target gain</th><th className="px-3 py-2">Held-out gain</th><th className="px-3 py-2">Locality KL</th></tr>
                  </thead>
                  <tbody>
                    {romeRows.map((row, i) => (
                      <tr key={`${row.model}-${row.fact_id}-${row.layer_condition}-${i}`} className="border-t border-outline-variant/20">
                        <td className="px-3 py-2 whitespace-nowrap">{row.model === "gpt2-medium" ? "Medium" : "Large"}</td>
                        <td className="px-3 py-2"><span className="font-medium">{row.fact_id}</span><div className="text-xs text-on-surface-variant">{row.original_target} → {row.counterfactual_target}</div></td>
                        <td className="px-3 py-2 whitespace-nowrap">{row.layer_condition.replaceAll("_", " ")}</td>
                        <td className="px-3 py-2 font-mono">{row.layer ?? "—"}{row.tracing_selected_layer != null ? ` (trace ${row.tracing_selected_layer})` : ""}</td>
                        <td className="px-3 py-2 font-mono">{fmt(row.target_gain_edit_prompt)}</td>
                        <td className="px-3 py-2 font-mono">{fmt(row.mean_heldout_paraphrase_gain)}</td>
                        <td className="px-3 py-2 font-mono">{fmt(row.locality_kl, 5)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </section>}

        {research === "Run details" && <section className="card p-4 md:p-6 mt-5" aria-labelledby="repro-title">
          <div className="flex flex-wrap justify-between items-start gap-3 mb-4"><div><h2 id="repro-title" className="text-lg md:text-xl font-semibold">Reproducibility &amp; exports</h2><p className="muted mt-1">Record the current live trace and the notebook run metadata separately.</p></div>
            <div className="flex flex-wrap gap-2"><button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={exportJson} disabled={!result}>Export live trace JSON</button><button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={() => exportRows("rome_filtered_results.csv", romeRows as unknown as Record<string, unknown>[])} disabled={!romeRows.length}>Export displayed ROME rows</button><button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={() => exportRows("displayed_artifact_rows.csv", filteredArtifacts.flatMap((a) => a.rows || []))} disabled={!filteredArtifacts.some((a) => a.rows?.length)}>Export filtered artifact rows</button></div>
          </div>
          <div className="grid md:grid-cols-2 gap-3">
            <div className="rounded-lg bg-surface-low p-4"><h3 className="font-semibold mb-2">Current live trace</h3><dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm"><dt className="text-on-surface-variant">Model/source</dt><dd>{result ? `${resultModel} · Hugging Face openai-community/${resultModel}` : "Run a trace to populate"}</dd><dt className="text-on-surface-variant">Notebook reference hash</dt><dd className="font-mono">{resultModel === "gpt2-medium" ? mediumConfig?.run_hash || "—" : largeConfig?.run_hash || "—"}</dd><dt className="text-on-surface-variant">Device</dt><dd>{result?.meta.device || backend?.device || "—"}</dd><dt className="text-on-surface-variant">Settings</dt><dd>{result ? `noise=${result.meta.noise_mult}, window=${result.meta.window}, seeds=${result.meta.seeds.join(",")}` : "—"}</dd><dt className="text-on-surface-variant">Prompt</dt><dd className="break-words">{result?.input.prompt || "—"}</dd><dt className="text-on-surface-variant">Token count</dt><dd>{result?.tokens.count ?? "—"}</dd></dl><p className="text-xs text-on-surface-variant mt-2">The reference hash identifies the saved notebook run; the GUI does not recompute a hash for this live trace.</p></div>
            <div className="rounded-lg bg-surface-low p-4"><h3 className="font-semibold mb-2">Saved study provenance</h3><dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-sm"><dt className="text-on-surface-variant">Medium</dt><dd>Hugging Face <span className="font-mono">openai-community/gpt2-medium</span> · hash <span className="font-mono">{mediumConfig?.run_hash || "—"}</span></dd><dt className="text-on-surface-variant">Large</dt><dd>Hugging Face <span className="font-mono">openai-community/gpt2-large</span> · hash <span className="font-mono">{largeConfig?.run_hash || "—"}</span></dd><dt className="text-on-surface-variant">Settings</dt><dd>{mediumConfig ? `noise=${mediumConfig.noise_mult}, seeds=${(mediumConfig.seeds || []).join(",")}, window radii=${JSON.stringify(mediumConfig.window_radius || {})}` : "Load the result bundle"}</dd><dt className="text-on-surface-variant">Valid prompts</dt><dd>Medium {mediumConfig?.n_main ?? "—"} · Large {largeConfig?.n_main ?? "—"} · paired {pairedCount || "—"}</dd><dt className="text-on-surface-variant">ROME facts</dt><dd>{romeFacts.size || "—"} distinct facts in the displayed ROME results</dd><dt className="text-on-surface-variant">Run config</dt><dd><button className="underline text-primary" onClick={() => exportJsonFile("model_run_configs.json", { medium: mediumConfig, large: largeConfig })} disabled={!mediumConfig && !largeConfig}>Download model run settings (JSON)</button></dd></dl></div>
          </div>
        </section>}

        {research === "Notebook results" && <>
        <section id="experiment-overview" className="card p-4 md:p-5 mb-4" aria-label="Results overview">
          <div className="flex flex-wrap justify-between gap-3 items-start mb-4"><div><h2 className="font-semibold text-lg">Results overview</h2><p className="muted mt-1">Counts summarize the saved notebook bundle; filters narrow the artifact browser below.</p></div>
            <button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={() => exportRows("filtered_experiment_rows.csv", filteredArtifacts.flatMap((a) => a.rows || []))}>Export filtered rows</button>
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 mb-4">
            <Metric label="Valid Medium prompts" value={validPromptCount ? String(validPromptCount) : "—"} />
            <Metric label="Paired across models" value={pairedCount ? String(pairedCount) : "—"} />
            <Metric label="Categories represented" value={String(uniqueCategories.size || "—")} />
            <Metric label="Saved artifacts" value={String(artifacts.length || "—")} />
          </div>
          <div className="rounded-lg bg-surface-low p-3 text-sm mb-4">
            <span className="font-semibold">Main finding snapshot: </span>
            {modelComparisonSummary?.hook_resid_pre_gaussian ? `For the paired ${pairedCount}-prompt comparison, Gaussian residual-stream peaks averaged ${fmt(modelComparisonSummary.hook_resid_pre_gaussian.medium_peak_depth_pct_mean, 1)}% depth in Medium and ${fmt(modelComparisonSummary.hook_resid_pre_gaussian.large_peak_depth_pct_mean, 1)}% in Large; the mean shift was ${fmt(modelComparisonSummary.hook_resid_pre_gaussian.large_minus_medium_depth_pp_mean, 1)} percentage points (95% bootstrap CI ${fmt(modelComparisonSummary.hook_resid_pre_gaussian.depth_shift_bootstrap_95ci_pp?.[0], 1)} to ${fmt(modelComparisonSummary.hook_resid_pre_gaussian.depth_shift_bootstrap_95ci_pp?.[1], 1)} pp).` : "Load the saved experiment bundle to show paired model findings."}
            <span className="block text-xs text-on-surface-variant mt-1">Prompt counts and model comparisons use their documented validity filters; they are not interchangeable denominators.</span>
          </div>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
            <label className="text-xs text-on-surface-variant">Model<select className="input mt-1" value={overviewModel} onChange={(e) => setOverviewModel(e.target.value)}><option value="all">All models</option><option value="gpt2-medium">GPT-2 Medium</option><option value="gpt2-large">GPT-2 Large</option><option value="comparison">Cross-model</option></select></label>
            <label className="text-xs text-on-surface-variant">Category<select className="input mt-1" value={overviewCategory} onChange={(e) => setOverviewCategory(e.target.value)}><option value="all">All categories</option>{categoryOptions.map((c) => <option key={c} value={c}>{c}</option>)}</select></label>
            <label className="text-xs text-on-surface-variant">Component<select className="input mt-1" value={overviewComponent} onChange={(e) => setOverviewComponent(e.target.value)}><option value="all">All components</option>{COMPS.map((c) => <option key={c} value={c}>{c}</option>)}</select></label>
            <label className="text-xs text-on-surface-variant">Experiment<select className="input mt-1" value={overviewExperiment} onChange={(e) => setOverviewExperiment(e.target.value)}><option value="all">All experiments</option><option value="paraphrase">Paraphrase</option><option value="category">Category</option><option value="noise">Noise sweep</option><option value="baseline">Baseline</option><option value="rome">ROME</option><option value="model_comparison">Model comparison</option></select></label>
          </div>
          <p className="text-xs text-on-surface-variant mt-2">Artifact filter: {filteredArtifacts.length} of {artifacts.length} · valid sample: Medium {mediumConfig?.n_main ?? "—"}, Large {largeConfig?.n_main ?? "—"}, paired {pairedCount || "—"}</p>
        </section>

        <section className="card p-4 md:p-6 mt-5" aria-labelledby="full-results-title">
          <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
            <div>
              <h2 id="full-results-title" className="text-lg md:text-xl font-semibold">Full notebook experiment results</h2>
              <p className="muted mt-1 max-w-3xl">Browse the saved core and bonus analyses: model-size comparison, category results, paraphrase stability, random baselines, noise sweeps, ROME outputs, tables, and figures. These are loaded from the notebook bundle; the GUI does not rerun experiments.</p>
            </div>
            <button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={refreshExperimentResults} disabled={experimentResultsLoading}>
              {experimentResultsLoading ? "Loading…" : "Refresh bundle"}
            </button>
          </div>

          {experimentResultsError ? (
            <div className="rounded-lg bg-error-container text-on-error-container p-3 text-sm">{experimentResultsError}</div>
          ) : experimentResultsLoading && !experimentResults ? (
            <p className="text-sm text-on-surface-variant">Loading experiment bundle…</p>
          ) : !experimentResults?.available ? (
            <div className="rounded-lg bg-surface-low p-4 text-sm text-on-surface-variant">
              {experimentResults?.message || "The experiment bundle is not installed yet."} After the notebook has produced its outputs, run its final packaging cell, then extract <span className="font-mono">gui_experiment_results.zip</span> into the project root and refresh this section.
            </div>
          ) : (
            <>
              <div className="flex flex-wrap gap-2 mb-4 text-xs">
                <span className="px-2.5 py-1 rounded-full bg-primary-fixed text-on-primary-fixed">{experimentResults.counts?.tables ?? 0} tables</span>
                <span className="px-2.5 py-1 rounded-full bg-secondary-fixed text-on-secondary-fixed">{experimentResults.counts?.figures ?? 0} figures</span>
                <span className="px-2.5 py-1 rounded-full bg-tertiary-fixed text-on-tertiary-fixed">{experimentResults.counts?.json_files ?? 0} JSON summaries / inputs</span>
                {experimentResults.generated_from_existing_outputs && <span className="px-2.5 py-1 rounded-full bg-surface-high text-on-surface-variant">Collected from saved outputs</span>}
              </div>
              {(["gpt2-medium", "gpt2-large", "comparison", "inputs"] as const).map((group) => {
                const groupArtifacts = filteredArtifacts.filter((a) => a.model === group);
                if (!groupArtifacts.length) return null;
                const groupLabel = group === "gpt2-medium" ? "GPT-2 Medium" : group === "gpt2-large" ? "GPT-2 Large" : group === "comparison" ? "Cross-model comparison" : "Input datasets";
                return (
                  <div key={group} className="mb-5 last:mb-0">
                    <h3 className="font-semibold mb-2">{groupLabel}<span className="ml-2 text-xs font-normal text-on-surface-variant">{groupArtifacts.length} artifacts</span></h3>
                    <div className="space-y-2">
                      {groupArtifacts.map((artifact: ExperimentArtifact) => (
                        <details key={`${artifact.model}-${artifact.relative_path}`} className="rounded-lg border border-outline-variant/30 bg-surface-low overflow-hidden">
                          <summary className="cursor-pointer px-3 py-2.5 flex flex-wrap items-center gap-2 text-sm">
                            <span className="font-medium">{artifact.name}</span>
                            <span className="px-2 py-0.5 rounded-full bg-surface-high text-xs text-on-surface-variant">{artifact.kind === "table" ? `${artifact.n_rows ?? 0} rows` : artifact.kind}</span>
                            <span className="ml-auto text-xs text-on-surface-variant">{artifact.section}</span>
                          </summary>
                          <div className="p-3 border-t border-outline-variant/20">
                            {artifact.read_error ? <p className="text-sm text-error">Could not read artifact: {artifact.read_error}</p> : artifact.kind === "figure" ? (
                              <img className="max-w-full h-auto rounded-md mx-auto" loading="lazy" src={artifact.asset_url ? apiAssetUrl(artifact.asset_url) : ""} alt={artifact.name} />
                            ) : artifact.kind === "table" ? (
                              <div className="overflow-auto max-h-[520px] rounded-md border border-outline-variant/20">
                                <table className="min-w-full text-xs text-left whitespace-nowrap">
                                  <thead className="sticky top-0 bg-surface-high text-on-surface-variant"><tr>{(artifact.columns || []).map((column) => <th key={column} className="px-2.5 py-2 font-semibold">{column}</th>)}</tr></thead>
                                  <tbody>{(artifact.rows || []).map((row, rowIndex) => <tr key={rowIndex} className="border-t border-outline-variant/20">{(artifact.columns || []).map((column) => <td key={column} className="px-2.5 py-1.5">{row[column] == null ? "" : String(row[column])}</td>)}</tr>)}</tbody>
                                </table>
                              </div>
                            ) : (
                              <pre className="max-h-[520px] overflow-auto rounded-md bg-surface-lowest p-3 text-xs whitespace-pre-wrap break-words">{JSON.stringify(artifact.content, null, 2)}</pre>
                            )}
                          </div>
                        </details>
                      ))}
                    </div>
                  </div>
                );
              })}
            </>
          )}
        </section></>}
        </>}
      </div>
    </main>
  );
}

function Field({ label, hint, children }: { label: string; hint?: string; children: any }) {
  return <div><label className="label block">{label}{children}</label>{hint && <p className="muted mt-1">{hint}</p>}</div>;
}
function Range({ label, value, min, max, step, onChange }: { label: string; value: string; min: number; max: number; step: number; onChange: (v: number) => void }) {
  return <div><div className="flex justify-between text-sm"><span>{label}</span><span className="font-mono">{value}<MetricHelp label={label} /></span></div><input suppressHydrationWarning className="w-full" aria-label={label} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(parseFloat(e.target.value))} /></div>;
}
function Metric({ label, value }: { label: string; value: string }) {
  return <div className="rounded-lg bg-surface-low p-3"><div className="text-xs text-on-surface-variant">{label}</div><div className="font-mono font-semibold mt-1">{value}<MetricHelp label={label} /></div></div>;
}

function LayerScrubber({ scores, selected, peakLayer, onSelect, maxLayer }: { scores: number[]; selected: number; peakLayer: number | null; onSelect: (l: number) => void; maxLayer: number }) {
  return (
    <div className="mt-4">
      <div className="flex items-center justify-between gap-2 mb-1.5">
        <span className="text-xs font-medium text-on-surface-variant">Layer navigator</span>
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono text-on-surface-variant">L{selected} / {maxLayer}<MetricHelp label="Layer" /></span>
          <input
            suppressHydrationWarning
            className="input !w-24 !py-1 text-xs"
            type="number"
            min={0}
            max={maxLayer}
            placeholder="Layer…"
            value={selected}
            onChange={(e) => { const v = parseInt(e.target.value, 10); if (!Number.isNaN(v) && v >= 0 && v <= maxLayer) onSelect(v); }}
          />
        </div>
      </div>
      <div className="flex items-end gap-[2px] h-14 rounded-lg bg-surface-low border border-outline-variant/20 p-1.5" role="group" aria-label="Select a layer">
        {scores.map((score, l) => {
          const isSelected = l === selected;
          const isPeak = peakLayer === l;
          return (
            <button
              key={l}
              type="button"
              title={`Layer ${l}`}
              aria-label={`Layer ${l}`}
              aria-pressed={isSelected}
              onClick={() => onSelect(l)}
              className={`flex-1 min-w-[2px] rounded-sm transition-all ${isSelected ? "bg-primary" : isPeak ? "bg-secondary-container" : "bg-tertiary/35 hover:bg-tertiary/70"}`}
              style={{ height: `${Math.max(6, clamp01(score) * 100)}%` }}
            />
          );
        })}
      </div>
      <div className="flex justify-between text-[10px] font-mono text-on-surface-variant mt-1"><span>L0</span><span>click a bar to jump · amber = peak</span><span>L{maxLayer}</span></div>
    </div>
  );
}

function HotspotsPanel({ hotspots, tokenLabels, comp, mode, selectedLayer, selectedToken, onSelect, onExportCsv, onExportPng }: {
  hotspots: Array<{ layer: number; token: number; value: number; delta: number; recovery: number }>;
  tokenLabels: string[]; comp: Comp; mode: TraceMode; selectedLayer: number; selectedToken: number;
  onSelect: (l: number, t: number) => void; onExportCsv: () => void; onExportPng: () => void;
}) {
  return (
    <div className="card p-4">
      <div className="flex flex-wrap items-start justify-between gap-3 mb-3">
        <div>
          <h3 className="font-semibold">Top hotspots</h3>
          <p className="text-xs text-on-surface-variant mt-0.5">The ten cells with the strongest recovery for <span className="font-mono">{comp}</span> under {mode === "gaussian" ? "Gaussian corruption" : "subject swap"}. Click a row to inspect it.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button suppressHydrationWarning className="btn-secondary !py-1.5 !px-3 text-sm" onClick={onExportCsv} disabled={!hotspots.length}>Export CSV</button>
          <button suppressHydrationWarning className="btn-secondary !py-1.5 !px-3 text-sm" onClick={onExportPng}>Export heatmap PNG</button>
        </div>
      </div>
      {hotspots.length ? (
        <div className="overflow-x-auto rounded-lg border border-outline-variant/30">
          <table className="w-full text-sm text-left">
            <thead className="bg-surface-low text-xs uppercase text-on-surface-variant">
              <tr>
                <th className="px-3 py-2">#</th>
                <th className="px-3 py-2">Layer</th>
                <th className="px-3 py-2">Token</th>
                <th className="px-3 py-2 text-right">Restored p(target)</th>
                <th className="px-3 py-2 text-right">Δ vs base</th>
                <th className="px-3 py-2 text-right">Recovery</th>
              </tr>
            </thead>
            <tbody>
              {hotspots.map((h, i) => {
                const active = h.layer === selectedLayer && h.token === selectedToken;
                return (
                  <tr
                    key={`${h.layer}-${h.token}`}
                    tabIndex={0}
                    aria-selected={active}
                    onClick={() => onSelect(h.layer, h.token)}
                    onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onSelect(h.layer, h.token); } }}
                    className={`border-t border-outline-variant/20 cursor-pointer transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-primary/50 ${active ? "bg-primary-fixed/50" : "hover:bg-surface-low"}`}
                    title={`Inspect layer ${h.layer}, token ${h.token}`}
                  >
                    <td className="px-3 py-2 font-mono text-on-surface-variant">{i + 1}</td>
                    <td className="px-3 py-2 font-mono">{h.layer}<MetricHelp label="Layer" /></td>
                    <td className="px-3 py-2"><span className="font-mono">{tokenLabels[h.token] ?? h.token}</span><span className="text-xs text-on-surface-variant"> (pos {h.token})</span></td>
                    <td className="px-3 py-2 font-mono text-right">{fmt(h.value)}<MetricHelp label="Restored p(target)" /></td>
                    <td className="px-3 py-2 font-mono text-right">{h.delta >= 0 ? "+" : ""}{fmt(h.delta)}<MetricHelp label="Delta vs baseline" /></td>
                    <td className="px-3 py-2 font-mono text-right">{pct(h.recovery)}<MetricHelp label="Recovery" /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : <p className="text-sm text-on-surface-variant">No hotspots yet.</p>}
    </div>
  );
}

function HeadsPanel({ heads, seed }: { heads: NonNullable<TraceResponse["heads"]>; seed: number }) {
  const [scope, setScope] = useState<"all" | "subject">("all");
  const matrix = scope === "all" ? heads.attribution : heads.attribution_subject;
  const denom = Math.max(1e-12, heads.p_clean - heads.p_corrupt);

  const flat = useMemo(() => {
    const cells: Array<{ layer: number; head: number; attr: number }> = [];
    matrix.forEach((row, layer) => row.forEach((attr, head) => cells.push({ layer, head, attr })));
    cells.sort((a, b) => b.attr - a.attr);
    return cells;
  }, [matrix]);
  const top = flat.slice(0, 10);
  const maxAbs = Math.max(1e-9, ...flat.map((c) => Math.abs(c.attr)));

  return (
    <div className="card p-4 min-w-0 xl:col-span-2">
      <div className="flex flex-wrap items-start justify-between gap-3 mb-2">
        <div>
          <h3 className="font-semibold">Which heads? (attribution patching)</h3>
          <p className="text-xs text-on-surface-variant mt-0.5 max-w-3xl">
            Linearised causal effect of every attention head's output (hook_z) on p(target):
            gradient of the corrupted pass × (clean − corrupt) activation difference, summed over
            positions (seed {seed}). Positive = the head's clean contribution pushes toward the
            answer. A cheap estimate — one backward pass instead of one pass per head.
          </p>
        </div>
        <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1">
          {(["all", "subject"] as const).map((s) => (
            <button key={s} aria-pressed={scope === s} className={`chip ${scope === s ? "chip-active" : "chip-inactive"} !rounded-md text-xs`} onClick={() => setScope(s)}>
              {s === "all" ? "All positions" : "Subject only"}
            </button>
          ))}
        </div>
      </div>
      <div className="grid gap-4 lg:grid-cols-2 min-w-0">
        <div className="min-w-0">
          <div className="text-xs font-medium text-on-surface-variant mb-1">Top 10 heads<MetricHelp label="Head attribution" text="Attribution-patching estimate of each head's causal effect on the target probability: gradient on the corrupted pass times the clean − corrupt difference in that head's output. Bars show the effect as a percentage of the clean-to-corrupt probability gap. Positive values mean the head supports the answer; this is a linear shortlist, not an exact per-head measurement." /></div>
          <div className="rounded-lg bg-surface-low border border-outline-variant/20 p-2">
            <Plot
              data={[{
                type: "bar", orientation: "h",
                y: top.map((c) => `L${c.layer}·H${c.head}`).reverse(),
                x: top.map((c) => (c.attr / denom) * 100).reverse(),
                marker: { color: "#7c3aed" },
                hovertemplate: "%{y}<br>%{x:.1f}% of clean−corrupt gap<extra></extra>",
              }]}
              layout={{ autosize: true, height: 300, margin: { l: 70, r: 16, t: 8, b: 46 }, xaxis: { title: { text: "% of gap (linear estimate)" } }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" }}
              config={{ responsive: true, displaylogo: false }}
              style={{ width: "100%" }}
            />
          </div>
        </div>
        <div className="min-w-0">
          <div className="text-xs font-medium text-on-surface-variant mb-1">All {heads.n_heads} heads per layer<MetricHelp label="Head attribution heatmap" text="Every layer × head cell, coloured by the same attribution estimate. Purple pushes toward the target answer; teal pulls away. The colour scale is symmetric around zero, so equal depths in both directions have equal magnitude. The all-positions vs subject-only toggle changes which token positions are summed." /></div>
          <div className="rounded-lg bg-surface-low border border-outline-variant/20 p-2">
            <Plot
              data={[{
                type: "heatmap", z: matrix,
                y: matrix.map((_, l) => `L${l}`),
                colorscale: [[0, "#0d9488"], [0.5, "#fbfaff"], [1, "#7c3aed"]],
                zmin: -maxAbs, zmax: maxAbs,
                hovertemplate: "%{y}<br>head %{x}<br>attr %{z:.4f}<extra></extra>",
                showscale: false,
              }]}
              layout={{ autosize: true, height: 300, margin: { l: 48, r: 8, t: 8, b: 40 }, xaxis: { title: { text: "Head" }, dtick: 2 }, yaxis: { autorange: "reversed", dtick: 4 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)" }}
              config={{ responsive: true, displaylogo: false }}
              style={{ width: "100%" }}
            />
          </div>
          <p className="text-xs text-on-surface-variant mt-2">
            Teal = the head's clean contribution pulls <em>away</em> from the answer; purple = pushes toward it.
            Attribution patching is a linear estimate — treat the ranking as a shortlist for targeted restoration, not a measurement.
          </p>
        </div>
      </div>
    </div>
  );
}

function SavedComparisonPanel({ summary, figures, rows, onExportCsv }: {
  summary: any;
  figures: ExperimentArtifact[];
  rows: Array<Record<string, any>>;
  onExportCsv: (filename: string, rows: Record<string, unknown>[]) => void;
}) {
  const [method, setMethod] = useState<TraceMode>("gaussian");
  const run = summary?.run || {};
  const statsFor = (c: Comp) => summary?.[`${c}_${method}`];
  const fmtP = (p: number | null | undefined) => p == null || Number.isNaN(p) ? "—" : p < 0.001 ? "<0.001" : p.toFixed(3);
  const signed = (n: number | null | undefined, d = 1) => n == null || Number.isNaN(n) ? "—" : `${n >= 0 ? "+" : ""}${n.toFixed(d)}`;
  const filteredRows = rows.filter((r) => String(r.method) === method);
  const exclusions: Array<{ prompt: string; reason: string }> = run.large_exclusions || [];

  return (
    <section className="card p-4 md:p-5 mb-4" aria-label="Saved notebook model comparison">
      <div className="flex flex-wrap items-start justify-between gap-3 mb-1">
        <div>
          <h2 className="font-semibold text-lg">Saved notebook comparison</h2>
          <p className="muted mt-1 max-w-3xl">Medium vs Large across the study facts, computed by the notebook ({run.n_paired_prompts ?? "—"} paired prompts, seeds {(run.seeds || []).join(", ") || "—"}, noise ×{run.noise_mult ?? "—"}). These are not results for your current prompt — use the live comparison below for that.</p>
        </div>
        <div className="inline-flex rounded-lg bg-surface-low p-1 gap-1">
          {(["gaussian", "swap"] as TraceMode[]).map((m) => (
            <button key={m} aria-pressed={method === m} className={`chip ${method === m ? "chip-active" : "chip-inactive"} !rounded-md`} onClick={() => setMethod(m)}>{m === "gaussian" ? "Gaussian corruption" : "Swap control"}</button>
          ))}
        </div>
      </div>
      <p className="text-xs text-on-surface-variant mb-3">Runs <span className="font-mono">{run.medium_run_hash || "—"}</span> (Medium, {run.medium_layers ?? "—"} layers) vs <span className="font-mono">{run.large_run_hash || "—"}</span> (Large, {run.large_layers ?? "—"} layers).</p>

      <div className="overflow-x-auto rounded-lg border border-outline-variant/30 mb-4">
        <table className="w-full text-sm text-left">
          <thead className="bg-surface-low text-xs uppercase text-on-surface-variant">
            <tr>
              <th className="px-3 py-2">Component</th>
              <th className="px-3 py-2 text-right">Medium peak depth</th>
              <th className="px-3 py-2 text-right">Large peak depth</th>
              <th className="px-3 py-2 text-right">Shift (pp, 95% CI)</th>
              <th className="px-3 py-2 text-right">Wilcoxon p (Bonferroni)</th>
              <th className="px-3 py-2 text-right">Depth-curve r</th>
            </tr>
          </thead>
          <tbody>
            {COMPS.map((c) => {
              const s = statsFor(c);
              const ci = s?.depth_shift_bootstrap_95ci_pp;
              return (
                <tr key={c} className="border-t border-outline-variant/20">
                  <td className="px-3 py-2 font-mono">{COMP_SHORT[c]}</td>
                  <td className="px-3 py-2 font-mono text-right">{s ? pct(s.medium_peak_depth_pct_mean) : "—"}</td>
                  <td className="px-3 py-2 font-mono text-right">{s ? pct(s.large_peak_depth_pct_mean) : "—"}</td>
                  <td className="px-3 py-2 font-mono text-right">{s ? signed(s.large_minus_medium_depth_pp_mean) : "—"}{ci && <span className="text-xs text-on-surface-variant"> [{signed(ci[0])}, {signed(ci[1])}]</span>}</td>
                  <td className="px-3 py-2 font-mono text-right">{s ? fmtP(s.wilcoxon_p_relative_depth_bonferroni_6_tests) : "—"}</td>
                  <td className="px-3 py-2 font-mono text-right">{s ? fmt(s.relative_depth_mean_curve_correlation, 3) : "—"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {figures.length > 0 && (
        <div className={`grid gap-3 mb-4 ${figures.length >= 3 ? "md:grid-cols-2 xl:grid-cols-3" : "md:grid-cols-2"}`}>
          {figures.map((f) => (
            <figure key={f.relative_path} className="rounded-lg bg-surface-low border border-outline-variant/20 p-2 min-w-0">
              <img src={apiAssetUrl(f.asset_url!)} alt={f.name.replace(/^model_size_|\.png$/g, "").replaceAll("_", " ")} loading="lazy" className="w-full h-auto rounded" />
              <figcaption className="text-xs text-on-surface-variant mt-1.5 px-1">{f.name.replace(/^model_size_|\.png$/g, "").replaceAll("_", " ")}</figcaption>
            </figure>
          ))}
        </div>
      )}

      <details className="rounded-lg bg-surface-low border border-outline-variant/20">
        <summary className="cursor-pointer select-none px-3 py-2 text-sm font-medium flex items-center justify-between gap-2">
          <span>Per-prompt peaks ({filteredRows.length} rows · {method})</span>
          <span className="text-xs text-on-surface-variant font-normal">open to browse or export</span>
        </summary>
        <div className="px-3 pb-3">
          {exclusions.length > 0 && (
            <p className="text-xs text-on-surface-variant mb-2">Excluded for Large: {exclusions.map((e) => `${e.prompt} (${e.reason})`).join("; ")}.</p>
          )}
          <div className="flex justify-end mb-2">
            <button className="btn-secondary !py-1.5 !px-3 text-sm" onClick={() => onExportCsv(`saved_model_comparison_${method}.csv`, filteredRows)} disabled={!filteredRows.length}>Export these rows (CSV)</button>
          </div>
          <div className="overflow-auto max-h-[420px] rounded-lg border border-outline-variant/30">
            <table className="w-full text-sm text-left">
              <thead className="bg-surface-low text-xs uppercase text-on-surface-variant sticky top-0">
                <tr>
                  <th className="px-3 py-2">Prompt</th>
                  <th className="px-3 py-2">Component</th>
                  <th className="px-3 py-2 text-right">Med L</th>
                  <th className="px-3 py-2 text-right">Med depth</th>
                  <th className="px-3 py-2 text-right">Lrg L</th>
                  <th className="px-3 py-2 text-right">Lrg depth</th>
                  <th className="px-3 py-2 text-right">Shift pp</th>
                  <th className="px-3 py-2 text-right">Med value</th>
                  <th className="px-3 py-2 text-right">Lrg value</th>
                </tr>
              </thead>
              <tbody>
                {filteredRows.map((r, i) => (
                  <tr key={`${r.prompt}-${r.component}-${i}`} className="border-t border-outline-variant/20 hover:bg-surface-low/60">
                    <td className="px-3 py-2 max-w-[260px] truncate" title={String(r.prompt)}>{r.prompt}</td>
                    <td className="px-3 py-2 font-mono text-xs">{COMP_SHORT[(r.component as Comp)] || r.component}</td>
                    <td className="px-3 py-2 font-mono text-right">{r.medium_peak_layer ?? "—"}</td>
                    <td className="px-3 py-2 font-mono text-right">{pct(r.medium_peak_depth_pct)}</td>
                    <td className="px-3 py-2 font-mono text-right">{r.large_peak_layer ?? "—"}</td>
                    <td className="px-3 py-2 font-mono text-right">{pct(r.large_peak_depth_pct)}</td>
                    <td className="px-3 py-2 font-mono text-right">{signed(r.large_minus_medium_depth_pp)}</td>
                    <td className="px-3 py-2 font-mono text-right">{fmt(r.medium_peak_value)}</td>
                    <td className="px-3 py-2 font-mono text-right">{fmt(r.large_peak_value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </details>
    </section>
  );
}

function EmptyState() {
  return (
    <div className="card p-8 md:p-12 text-center min-h-[420px] flex flex-col items-center justify-center gap-4">
      <div className="w-14 h-14 rounded-2xl bg-primary-fixed text-on-primary-fixed flex items-center justify-center text-2xl font-bold">MF</div>
      <h3 className="text-xl font-semibold">Ready to trace a medical fact</h3>
      <p className="text-on-surface-variant max-w-2xl">Enter a subject, continuation, target token, and swap control. Run tracing to see where restoring clean activations recovers the target probability most strongly.</p>
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-left w-full max-w-3xl mt-2">
        {["1. Enter fact & target", "2. Run Gaussian + Swap tracing", "3. Inspect peak layer/token/component"].map((s) => <div key={s} className="rounded-lg bg-surface-low p-3 text-sm font-medium">{s}</div>)}
      </div>
    </div>
  );
}

function GuidePanel({ onClose }: { onClose: () => void }) {
  return (
    <div className="card p-4 md:p-5 mb-4 md:mb-5 border-primary/15">
      <div className="flex items-center justify-between gap-2 mb-3">
        <h2 className="font-semibold text-lg">How it works</h2>
        <button suppressHydrationWarning className="chip chip-inactive !py-1 !px-3 text-sm" onClick={onClose}>Close</button>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-sm">
        <div className="rounded-lg bg-surface-low p-3"><div className="font-semibold mb-1">Gaussian corruption</div><div className="text-on-surface-variant">Adds Gaussian noise to subject token embeddings (scaled by NOISE_MULT × embed std), then restores clean activations at specific layer/token/component locations.</div></div>
        <div className="rounded-lg bg-surface-low p-3"><div className="font-semibold mb-1">Swap control</div><div className="text-on-surface-variant">Replaces subject with a control subject (same tokenized length). Restoring clean activations tests whether recovery is fact-specific.</div></div>
        <div className="rounded-lg bg-surface-low p-3"><div className="font-semibold mb-1">Reading the heatmap</div><div className="text-on-surface-variant">Rows are layers (0–23), columns are prompt tokens. Darker cells mean stronger target-probability recovery. The amber outline marks the peak hotspot.</div></div>
      </div>
    </div>
  );
}

function SummaryBanner({ result, peak, mode, tokenLabels, onJump, onMode, onExport }: { result: TraceResponse | null; peak: Peak | null; mode: TraceMode; tokenLabels: string[]; onJump: () => void; onMode: (m: TraceMode) => void; onExport: () => void }) {
  const ratio = result ? (mode === "gaussian" ? result.metrics.corrupt_ratio : result.metrics.p_swap / Math.max(1e-12, result.metrics.p_clean_swap)) : null;
  return (
    <div className="card p-4 md:p-5 relative overflow-hidden">
      <div className="absolute left-0 top-0 bottom-0 w-1.5 bg-secondary-container" />
      <div className="pl-2 flex flex-wrap items-center justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-lg font-semibold">{result ? "Strongest change detected" : "Ready to trace a medical fact"}</h2>
            {result && <span className="px-2 py-0.5 rounded-full bg-secondary-fixed text-on-secondary-fixed text-xs font-semibold">Peak Hotspot</span>}
            {result && <span className={`px-2 py-0.5 rounded-full text-xs font-semibold ${mode === "gaussian" ? "bg-primary-fixed text-on-primary-fixed" : "bg-tertiary-fixed text-on-tertiary-fixed"}`}>{mode === "gaussian" ? "Gaussian" : "Swap"}</span>}
          </div>
          <p className="font-mono text-sm md:text-base mt-1 text-on-surface">{result && peak ? `Layer ${peak.layer} · Token '${tokenLabels[peak.token_pos] ?? peak.token_pos}' · ${peak.component}` : "Enter a fact and click Run Tracing"}</p>
          <p className="muted mt-1 max-w-3xl">{result ? "Restoring clean activations here recovered the target probability the most, suggesting this location is causally important for the fact." : "Causal tracing corrupts the subject, restores clean activations at specific layer/token/component locations, and shows where probability recovers."}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button suppressHydrationWarning className="btn-primary !py-1.5 !px-3 text-sm" onClick={onJump} disabled={!result}>Jump to peak</button>
          <button suppressHydrationWarning className={`chip !py-1.5 !px-3 text-sm ${mode === "gaussian" ? "chip-active" : "chip-inactive"}`} aria-pressed={mode === "gaussian"} onClick={() => onMode("gaussian")} disabled={!result}>View Gaussian</button>
          <button suppressHydrationWarning className={`chip !py-1.5 !px-3 text-sm ${mode === "swap" ? "chip-active" : "chip-inactive"}`} aria-pressed={mode === "swap"} onClick={() => onMode("swap")} disabled={!result}>View Swap control</button>
          <button suppressHydrationWarning className="btn-secondary !py-1.5 !px-3 text-sm" onClick={onExport} disabled={!result}>Export JSON</button>
        </div>
      </div>
      <div className="pl-2 mt-4 grid grid-cols-2 md:grid-cols-6 gap-3">
        {[
          ["Peak recovery", result && peak ? `${peak.delta_vs_corrupt >= 0 ? "+" : ""}${fmt(peak.delta_vs_corrupt)}` : "—"],
          ["p_clean", result ? fmt(result.metrics.p_clean) : "—"],
          [mode === "gaussian" ? "p_corrupt" : "p_swap", result ? fmt(mode === "gaussian" ? result.metrics.p_corrupt : result.metrics.p_swap) : "—"],
          ["Ratio vs clean", result ? fmt(ratio) : "—"],
          ["Seeds", result ? String(result.meta.n_seeds) : "—"],
          ["Restoration check", result ? (result.reference[mode].passed ? "pass" : "fail") : "—"],
        ].map(([k, v]) => <Metric key={k} label={k} value={v} />)}
      </div>
      {result && (
        <div className="pl-2 mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-on-surface-variant">
          <span>
            Reference restore-all: p=<span className="font-mono">{fmt(result.reference[mode].p_restore_all)}</span><MetricHelp label="Restore-all probability" text="Target probability when all cached clean layer/component states are restored. It should closely match p_clean; this is a sanity check on the restoration path." /> vs clean <span className="font-mono">{fmt(result.reference[mode].p_clean)}</span><MetricHelp label="p_clean" /> (|Δ|={result.reference[mode].abs_diff.toExponential(1)}<MetricHelp label="Reference absolute difference" text="Absolute difference between restore-all and clean probability. Below 0.0001 passes the check. Scientific notation such as 1e−5 means 0.00001." />, fraction <span className="font-mono">{fmt(result.reference[mode].restoration_fraction, 3)}</span><MetricHelp label="Restoration fraction" text="(restore-all − baseline) / (clean − baseline). A value near 1 means full recovery of the gap. If the gap is effectively zero, the code returns 1 as a fallback, which is not evidence of a meaningful recovery." />)
          </span>
          <span className={`px-2 py-0.5 rounded-full font-semibold ${result.reference[mode].passed ? "bg-tertiary-fixed text-on-tertiary-fixed" : "bg-error-container text-on-error-container"}`}>
            {result.reference[mode].passed ? "Restoration verified" : "Restoration mismatch"}
          </span>
          {mode === "gaussian" && (
            <span>p_corrupt spread across seeds: ±<span className="font-mono">{fmt(result.metrics.p_corrupt_std)}</span><MetricHelp label="Seed spread" text="Standard deviation of corrupted target probability over the noise seeds. It measures variation between draws, not a confidence interval or standard error. With one seed it is zero by construction." /></span>
          )}
        </div>
      )}
    </div>
  );
}

function Heatmap({ grid, tokenLabels, selectedLayer, selectedToken, peak, comp, highlightTop5, small, onSelect }: {
  grid: number[][]; tokenLabels: string[]; selectedLayer: number; selectedToken: number; peak: Peak | null; comp: Comp; highlightTop5: boolean; small?: boolean; onSelect: (l: number, t: number) => void;
}) {
  const z = grid.length ? grid : [[0]];
  const x = tokenLabels.length ? tokenLabels : z[0].map((_, i) => String(i));
  const y = z.map((_, i) => `L${i}`);
  const flat = grid.flat();
  const sorted = [...flat].sort((a, b) => b - a);
  const cutoff = sorted[Math.max(0, Math.floor(sorted.length * 0.05) - 1)] ?? 1;
  const shapes: any[] = [];
  if (highlightTop5 && grid.length) {
    for (let l = 0; l < grid.length; l++) {
      for (let t = 0; t < (grid[l]?.length || 0); t++) {
        if (grid[l][t] >= cutoff && cutoff > 0) shapes.push({ type: "rect", x0: t - 0.5, x1: t + 0.5, y0: l - 0.5, y1: l + 0.5, line: { color: "#823cbf", width: 1 }, fillcolor: "rgba(0,0,0,0)" });
      }
    }
  }
  shapes.push({ type: "rect", x0: selectedToken - 0.5, x1: selectedToken + 0.5, y0: selectedLayer - 0.5, y1: selectedLayer + 0.5, line: { color: "#3525cd", width: 2 }, fillcolor: "rgba(0,0,0,0)" });
  if (peak && peak.component === comp) shapes.push({ type: "rect", x0: peak.token_pos - 0.5, x1: peak.token_pos + 0.5, y0: peak.layer - 0.5, y1: peak.layer + 0.5, line: { color: "#fea619", width: 3 }, fillcolor: "rgba(0,0,0,0)" });

  // react-plotly 2.6.0 binds its onClick listener before Plotly finishes
  // initialising the graph div, so the listener is silently dropped. Bind
  // plotly_click ourselves once the div is ready.
  const xRef = useRef(x);
  xRef.current = x;
  const selectRef = useRef(onSelect);
  selectRef.current = onSelect;
  const [graphDiv, setGraphDiv] = useState<any>(null);

  useEffect(() => {
    if (!graphDiv?.on) return;
    let cancelled = false;
    const handler = (data: any) => {
      if (cancelled) return;
      const p = data?.points?.[0];
      if (!p) return;
      const l = parseInt(String(p.y).replace("L", ""), 10);
      const labels = xRef.current;
      const width = labels.length || 1;
      const pi = p.pointIndex;
      const t = Array.isArray(pi) ? pi[1] : typeof pi === "number" ? pi % width : labels.indexOf(p.x);
      if (!Number.isNaN(l) && t >= 0) selectRef.current(l, t);
    };
    const timer = setTimeout(() => { if (!cancelled) graphDiv.on("plotly_click", handler); }, 150);
    return () => {
      cancelled = true;
      clearTimeout(timer);
      if (graphDiv.removeListener) graphDiv.removeListener("plotly_click", handler);
    };
  }, [graphDiv]);

  return (
    <Plot
      data={[{ z, x, y, type: "heatmap", colorscale: [[0, "#fbfaff"], [0.2, "#ede9fe"], [0.45, "#c084fc"], [0.75, "#9333ea"], [1, "#6b21a8"]], zmin: 0, zmax: 1, hovertemplate: "Layer %{y}<br>Token %{x}<br>Restored p(target)=%{z:.4f}<extra></extra>", showscale: false }]}
      layout={{ margin: { l: small ? 30 : 44, r: 10, t: 10, b: small ? 40 : 60 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", xaxis: { tickangle: -35, tickfont: { size: small ? 9 : 11, family: "JetBrains Mono" }, automargin: true }, yaxis: { tickfont: { size: small ? 9 : 11, family: "JetBrains Mono" }, autorange: "reversed", dtick: small ? 4 : 2, automargin: true }, shapes, height: small ? 260 : 430 }}
      config={{ displayModeBar: false, responsive: true }}
      style={{ width: "100%" }}
      onInitialized={(_figure: any, gd: any) => setGraphDiv(gd)}
    />
  );
}


