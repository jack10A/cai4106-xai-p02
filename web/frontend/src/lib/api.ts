export type TraceMode = "gaussian" | "swap";
export type Comp = "hook_resid_pre" | "hook_mlp_out" | "hook_attn_out";

export interface Peak {
  component: Comp;
  layer: number;
  token_pos: number;
  restored_p: number;
  delta_vs_corrupt: number;
  delta_vs_clean: number;
  recovery_pct: number;
}

export interface ReferenceCheck {
  p_restore_all: number;
  p_clean: number;
  p_base: number;
  abs_diff: number;
  restoration_fraction: number;
  passed: boolean;
}

export interface TraceResponse {
  ok: boolean;
  meta: {
    model_name?: string;
    device: string;
    embed_std: number;
    n_layers: number;
    components: Comp[];
    noise_mult: number;
    window: number;
    seed: number;
    seeds: number[];
    n_seeds: number;
    /** Foil token used for the logit difference, and whether it was chosen automatically. */
    foil?: string;
    foil_id?: number;
    foil_auto?: boolean;
  };
  input: {
    subject: string;
    continuation: string;
    target: string;
    swap_subject: string;
    prompt: string;
    swap_prompt: string;
    target_id: number;
  };
  tokens: {
    labels: string[];
    swap_labels: string[];
    count: number;
    swap_count: number;
    same_length: boolean;
  };
  metrics: {
    p_clean: number;
    p_corrupt: number;
    p_corrupt_std: number;
    corrupt_ratio: number;
    p_swap: number;
    p_clean_swap: number;
  };
  grids: {
    gaussian: Record<Comp, number[][]>;
    swap: Record<Comp, number[][]>;
  };
  /** One entry per seed; Gaussian only (swap tracing is deterministic). */
  grids_per_seed?: Record<Comp, number[][]>[];
  peaks: {
    gaussian: Peak;
    swap: Peak;
  };
  reference: {
    gaussian: ReferenceCheck;
    swap: ReferenceCheck;
  };
  /** Logit lens: p(target) read from the residual stream after each layer (entry 0 = embeddings). */
  lens?: { p_target_by_layer: number[]; position: string };
  /** Paired-ablation necessity curves (first seed): p(target) with clean activations swapped for corrupted ones. */
  ablation?: Record<Comp, { subject: number[]; final: number[] }>;
  ablation_seed?: number | null;
  /** Attention knockout (first seed): p(target) with subject→final attention blocked at each single layer. */
  knockout?: { p_target_by_layer: number[]; blocked: string } | null;
  /** Per-head attribution patching (first seed): [L, H] linearised causal effect of each head's hook_z. */
  heads?: HeadAttribution;
  /** Same estimate with logit(target) - logit(foil) as the objective (values are logit-difference units). */
  heads_logit_diff?: HeadAttribution;
  /** Logit difference logit(target) - logit(foil) at the final position. */
  metrics_logit_diff?: {
    foil: string;
    foil_auto: boolean;
    clean: number;
    corrupt: number;
    swap: number;
    clean_swap: number;
    gaussian_gap: number;
    swap_gap: number;
  };
  /** Logit-difference recovery fractions (1 = full restoration), same [L, T] shape as `grids`. */
  grids_logit_diff?: {
    gaussian: Record<Comp, number[][]>;
    swap: Record<Comp, number[][]>;
  };
  peaks_logit_diff?: { gaussian: Peak; swap: Peak };
  /** Is the target the model's top-1 prediction on the clean prompt? */
  top1?: {
    top1_token: string;
    top1_p: number;
    target_rank: number;
    target_p: number;
    is_top1: boolean;
  };
}

export interface HeadAttribution {
  metric?: "prob" | "logit_diff";
  p_clean: number;
  p_corrupt: number;
  attribution: number[][];
  attribution_subject: number[][];
  n_heads: number;
}

export interface ParaphraseVariant {
  continuation: string;
  prompt: string;
  p_clean: number;
  p_corrupt: number;
  peak: Record<Comp, Peak>;
  top5_layers: Record<Comp, number[]>;
}

export interface ParaphraseTestResponse {
  ok: boolean;
  variants: ParaphraseVariant[];
  comparison: Record<Comp, {
    peak_layers: number[];
    peak_tokens: number[];
    top5_layers: number[][];
    jaccard_vs_original: number[];
    mean_jaccard: number;
  }>;
}

export async function runParaphraseTest(payload: {
  model_name: string; subject: string; continuation: string; target: string;
  noise_mult: number; window: number; seed: number; paraphrases?: string[];
}): Promise<ParaphraseTestResponse> {
  const res = await fetch(`${API_BASE}/api/paraphrase-test`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Paraphrase test failed");
  return data;
}

export interface ValidateResponse {
  ok: boolean;
  model_name: "gpt2-medium" | "gpt2-large";
  prompt: string;
  swap_prompt: string;
  prompt_token_count: number;
  swap_prompt_token_count: number;
  subject_token_count: number;
  swap_subject_token_count: number;
  same_length: boolean;
  target_token_count: number;
  target_id: number | null;
  prompt_labels: string[];
  swap_labels: string[];
}

export interface RomeResultRow {
  model: string;
  fact_id: string;
  category: string;
  prompt: string;
  original_target: string;
  counterfactual_target: string;
  layer_condition: string;
  layer: number | null;
  tracing_selected_layer: number | null;
  target_probability_before: number | null;
  target_probability_after_edit_prompt: number | null;
  target_gain_edit_prompt: number | null;
  mean_heldout_paraphrase_gain: number | null;
  original_target_probability_before: number | null;
  original_target_probability_after: number | null;
  locality_kl: number | null;
  optimized_delta_norm: number | null;
}

export interface RomeResultsResponse {
  available: boolean;
  message?: string;
  source?: string;
  n_records?: number;
  records: RomeResultRow[];
  summary: Array<{
    model: string;
    layer_condition: string;
    n: number;
    mean_target_gain: number | null;
    mean_heldout_gain: number | null;
    mean_locality_kl: number | null;
  }>;
}

export interface ExperimentArtifact {
  name: string;
  kind: "table" | "json" | "figure";
  model: string;
  section: string;
  relative_path: string;
  asset_url?: string;
  columns?: string[];
  rows?: Array<Record<string, unknown>>;
  n_rows?: number;
  content?: unknown;
  read_error?: string;
}

export interface ExperimentResultsResponse {
  available: boolean;
  message?: string;
  title?: string;
  generated_from_existing_outputs?: boolean;
  counts?: { tables: number; json_files: number; figures: number };
  artifacts: ExperimentArtifact[];
}

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000";

export async function validateTrace(payload: any): Promise<ValidateResponse> {
  const res = await fetch(`${API_BASE}/api/validate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Validation failed");
  return data;
}

export async function runTrace(payload: any): Promise<TraceResponse & { _cache?: "hit" | "miss" }> {
  const res = await fetch(`${API_BASE}/api/trace`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Trace failed");
  const cache = res.headers.get("X-Trace-Cache");
  return cache === "hit" || cache === "miss" ? { ...data, _cache: cache } : data;
}

export async function health() {
  const res = await fetch(`${API_BASE}/api/health`);
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Health check failed");
  return data;
}

export async function getRomeResults(): Promise<RomeResultsResponse> {
  const res = await fetch(`${API_BASE}/api/rome-results`);
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Could not load ROME results");
  return data;
}

export async function getExperimentResults(): Promise<ExperimentResultsResponse> {
  const res = await fetch(`${API_BASE}/api/experiment-results`);
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Could not load experiment results");
  return data;
}

export function apiAssetUrl(path: string): string { return `${API_BASE}${path}`; }

export interface EditInput {
  model_name: string; subject: string; continuation: string; target: string;
  layer: number; new_target: string; control: string;
}
export interface EditResult {
  model: string; layer: number; prompt: string; target: string; new_target: string; control: string;
  old_before: number; old_after: number; new_before: number; new_after: number; locality_kl: number;
  settings?: {
    steps: number; lr: number; kl_weight: number; delta_weight: number;
    kl_control_prompts: number; key_bank_size: number; same_optimizer_settings_as_notebook: boolean; note: string;
  };
}
export async function runEdit(input: EditInput): Promise<EditResult> {
  const response = await fetch(apiAssetUrl("/api/rome-edit"), {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(input),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => null);
    throw new Error(typeof error?.detail === "string" ? error.detail : "Live edit failed. Check the backend log and input fields.");
  }
  return response.json();
}

export interface ExtraStatsRow {
  model: string; dataset: string; component: string; n_prompts: number;
  mean_shift_layers: number; sd_shift: number;
  ci95_prompt: [number, number]; ci95_template: [number, number]; ci95_category: [number, number];
  n_clusters_template: number; n_clusters_category: number;
  ci95_template_reliable: boolean; ci95_category_reliable: boolean;
  ci90_template: [number, number];
  equivalent_ci90_template_margin1: boolean; equivalent_ci90_template_margin2: boolean;
  tost_p_prompt_margin1_holm: number; tost_p_prompt_margin2_holm: number;
}
export interface ExtraStatsResponse {
  available: boolean; message?: string; title?: string;
  bootstrap?: { n_resamples: number; seed: number; min_clusters_for_reliable_interval: number };
  equivalence?: { margins_layers: number[]; definition: string; tests: string; margin_note: string };
  clusters?: Record<string, string>;
  top1?: Record<string, { extended_main_n: number; extended_main_top1_n: number; extended_main_top1_share: number }>;
  notebook_reproduction_check?: Array<{ model: string; component: string; recomputed: number; notebook: number; ok: boolean }>;
  results?: ExtraStatsRow[];
}
export async function getExtraStats(): Promise<ExtraStatsResponse> {
  const res = await fetch(`${API_BASE}/api/extra-stats`);
  const data = await res.json();
  if (!res.ok) throw new Error(data?.detail || "Could not load extra statistics");
  return data;
}
