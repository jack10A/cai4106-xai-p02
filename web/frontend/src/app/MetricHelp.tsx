"use client";

import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";

const explanations: Record<string, string> = {
  p_clean: "Probability of your target token on the original prompt, before corruption. A value of 0.70 means 70% probability for that next token, not 70% factual accuracy.",
  p_corrupt: "Probability of your target after noise is added to the subject. With multiple seeds, this is their mean. A lower value than p_clean means the noise disrupted this answer.",
  p_swap: "Probability of the original target after replacing the subject with your swap subject. The answer token stays the same; only the subject changes.",
  "Peak recovery": "Largest increase in target probability over the selected corruption baseline. This is a probability difference: +0.20 means +20 percentage points, not 20% of the lost probability.",
  "Ratio vs clean": "Corrupted or swapped target probability divided by clean probability. 0.20 means 20% of the original probability remains. Smaller values indicate stronger disruption; values above 1 mean the intervention increased it.",
  Seeds: "Number of random noise draws averaged for this trace. More seeds let you check sensitivity to the noise. They are not additional facts. Subject swapping is deterministic.",
  "Restoration check": "Pass means restoring all cached clean states returns target probability within 0.0001 of the clean value. This checks one implementation path, not every diagnostic or scientific conclusion.",
  "Restored p(target)": "Target-token probability after patching clean activations at the selected token and layer window into the corrupted or swapped run. 0.70 means 70% next-token probability.",
  "Delta vs clean": "Restored probability minus original clean probability. Zero matches the clean answer probability; a positive value exceeds it. Units are probability differences.",
  Recovery: "100 × (restored − baseline) / (clean − baseline). 100% recovers the entire lost probability; it can exceed 100%. This display clips negative values to zero. Interpretation requires clean probability to exceed baseline; a tiny gap makes the percentage unstable.",
  NOISE_MULT: "Noise standard deviation as a multiple of the model embedding standard deviation. 3.0 means three times that scale. It is not a probability or percentage.",
  WINDOW: "Layer radius around the selected centre. Radius 2 restores up to five layers (centre ±2), clipped at the first and last layers. Radius 0 restores one layer.",
  Seed: "Integer identifying the random noise draw. Reusing a seed and the same settings makes noise repeatable in the same environment. Its numerical size does not measure noise strength.",
  "Seeds to average": "How many consecutive noise seeds to average, starting from Seed. More seeds take longer; the swap control does not use random noise.",
  Layer: "Zero-based transformer-layer index: layer 0 is the first layer. Medium has layers 0–23; Large has 0–35. Tracing restores a window around this centre.",
  "Token count": "Number of model tokens, not words. A word can split into several tokens. These counts include the beginning-of-sequence token; equal prompt lengths are required for this swap implementation.",
  "Locality KL": "KL divergence between the control prompt's original and edited next-token distributions, in nats. Zero means no change; smaller values indicate less drift on this one control, not proof that the edit is safe elsewhere.",
};

function explanation(label: string) {
  if (explanations[label]) return explanations[label];
  if (label.includes("p(clean)")) return explanations.p_clean;
  if (label.includes("peak depth")) return "Peak layer divided by (number of layers − 1), expressed as a percentage. 0% is the first layer and 100% the last. L gives the zero-based layer index; depth is not confidence.";
  if (label.startsWith("Delta vs")) return "Restored target probability minus the selected corrupted or swap baseline. Positive values mean recovery. +0.10 means ten percentage points.";
  return undefined;
}

export default function MetricHelp({ label, text }: { label: string; text?: string }) {
  const description = text ?? explanation(label);
  const [position, setPosition] = useState<{ left: number; top?: number; bottom?: number } | null>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const id = useId();
  useEffect(() => {
    if (!position) return;
    const dismiss = (event: PointerEvent) => {
      if (!button.current?.contains(event.target as Node) && !panel.current?.contains(event.target as Node)) setPosition(null);
    };
    const key = (event: KeyboardEvent) => { if (event.key === "Escape") { setPosition(null); button.current?.focus(); } };
    const close = () => setPosition(null);
    document.addEventListener("pointerdown", dismiss);
    document.addEventListener("keydown", key);
    window.addEventListener("resize", close);
    window.addEventListener("scroll", close, true);
    return () => {
      document.removeEventListener("pointerdown", dismiss);
      document.removeEventListener("keydown", key);
      window.removeEventListener("resize", close);
      window.removeEventListener("scroll", close, true);
    };
  }, [position]);
  if (!description) return null;
  return <>
    <button ref={button} type="button" aria-label={`Explain ${label}`} aria-expanded={!!position}
      aria-controls={position ? id : undefined} aria-describedby={position ? id : undefined}
      onKeyDown={event => { if (event.key === "Enter" || event.key === " ") event.stopPropagation(); }}
      className="inline-flex items-center justify-center align-middle ml-1.5 h-6 w-6 shrink-0 rounded-full border border-primary/40 text-primary bg-primary-fixed/40 text-xs font-bold cursor-help focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
      onClick={event => {
        event.stopPropagation();
        if (position) { setPosition(null); return; }
        const r = event.currentTarget.getBoundingClientRect();
        const width = Math.min(320, window.innerWidth - 24);
        setPosition({ left: Math.max(12, Math.min(r.left, window.innerWidth - width - 12)),
          ...(r.bottom + 240 > window.innerHeight ? { bottom: window.innerHeight - r.top + 8 } : { top: r.bottom + 8 }) });
      }}>!</button>
    {position && createPortal(<div ref={panel} id={id} role="note"
      className="fixed z-[100] rounded-xl border border-outline-variant bg-surface p-4 shadow-xl text-sm text-on-surface normal-case font-normal text-left"
      style={{ ...position, width: "min(320px, calc(100vw - 24px))", maxHeight: "70vh", overflowY: "auto" }}>
      <div className="font-semibold mb-1">{label}</div>{description}
      <div className="text-xs text-on-surface-variant mt-2">Tap outside or press Escape to close.</div>
    </div>, document.body)}
  </>;
}
