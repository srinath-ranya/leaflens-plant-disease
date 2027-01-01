"use client";

import { Cpu } from "lucide-react";
import { ModelCard, pct } from "@/lib/api";

// compact: one line under the image picker (Diagnose page), so the whole flow fits on one screen
// short option labels: the registry names carry a tag after " · " that the menu has no room for
export const shortName = (m: ModelCard) => m.name.split(" · ")[0];

export function ModelSelectCompact({ models, value, onChange }: { models: ModelCard[]; value: string; onChange: (id: string) => void }) {
  return (
    <div className="min-w-0">
      <label htmlFor="model-c" className="label flex items-center gap-1.5">
        <Cpu className="h-3.5 w-3.5" /> Model
      </label>
      <select
        id="model-c"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="mt-1 h-11 w-full truncate rounded-xl border border-cream-300 bg-white pl-2.5 pr-7 text-sm font-medium"
        disabled={!models.length}
      >
        {!models.length && <option>Loading models…</option>}
        {GROUPS.map((label) => {
          const xs = models.filter((x) => groupOf(x) === label);
          return xs.length ? (
            <optgroup key={label} label={label}>
              {xs.map((x) => (
                <option key={x.id} value={x.id} title={x.name}>
                  {shortName(x)}
                </option>
              ))}
            </optgroup>
          ) : null;
        })}
      </select>
      <p className="mt-1.5 px-0.5 text-xs leading-snug text-ink-400">Pick a model to evaluate</p>
    </div>
  );
}

// one line under the Model and Crop menus: what the chosen model scores, and what the crop choice does
export function ModelSelect({ models, value, onChange }: { models: ModelCard[]; value: string; onChange: (id: string) => void }) {
  const m = models.find((x) => x.id === value);
  return (
    <div className="card p-5">
      <label htmlFor="model" className="label flex items-center gap-1.5">
        <Cpu className="h-3.5 w-3.5" /> Model
      </label>
      <select
        id="model"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="mt-2 w-full rounded-xl border border-cream-300 bg-white px-3 py-2.5 text-sm font-medium"
        disabled={!models.length}
      >
        {!models.length && <option>Loading models…</option>}
        {GROUPS.map((label) => {
          const xs = models.filter((x) => groupOf(x) === label);
          return xs.length ? (
            <optgroup key={label} label={label}>
              {xs.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.name}
                </option>
              ))}
            </optgroup>
          ) : null;
        })}
      </select>
      {m && (
        <div className="mt-3 grid grid-cols-3 gap-2 text-center">
          {[
            ["Lab photos", m.test_metrics.pv38?.acc],
            ["Field photos", fieldAcc(m)],
            ["Size", null],
          ].map(([k, v], i) => (
            <div key={String(k)} className="rounded-lg bg-cream-50 px-2 py-2">
              <div className="text-[10px] uppercase tracking-wider text-ink-400">{k}</div>
              <div className="font-display text-base text-forest-900">{i === 2 ? `${m.onnx_mb} MB` : pct(v as number | undefined)}</div>
            </div>
          ))}
        </div>
      )}
      {m && (
        <p className="mt-2 text-[11px] leading-relaxed text-ink-400">
          {m.description} Knows {m.n_classes} classes across {m.crops.length} crops. Test accuracy shown.
          {m.loaded === false && " This model loads on first use, so the first answer takes a few extra seconds."}
        </p>
      )}
    </div>
  );
}

export function fieldAcc(m: ModelCard): number | undefined {
  // field photos only: not the lab set, and not the leaf crops some models are also scored on
  const field = Object.entries(m.test_metrics).filter(([s]) => s !== "pv38" && s !== "plantdoc_leaf");
  const n = field.reduce((a, [, v]) => a + v.n, 0);
  return n ? field.reduce((a, [, v]) => a + v.acc * v.n, 0) / n : undefined;
}

// the two app models first (ViT-Small and the from-scratch KAN models were removed on 9 Dec 2026: lowest field accuracy)
const GROUPS = ["Recommended", "Other networks"];
const RECOMMENDED = ["convnext-combined", "effb0-combined"]; // ConvNeXt-T is the default

function groupOf(m: ModelCard): string {
  return RECOMMENDED.includes(m.id) ? "Recommended" : "Other networks";
}
