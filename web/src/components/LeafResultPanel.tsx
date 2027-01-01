"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, CircleHelp, Leaf, ShieldAlert } from "lucide-react";
import { LeafItem, LeafReport, LeafStatus, pct } from "@/lib/api";
import { cn } from "@/lib/cn";
import { ResultPanel, TruthStrip } from "@/components/ResultPanel";

// one colour per state; the label and icon always go with it (never colour alone)
const STATUS: Record<LeafStatus, { label: string; box: string; chip: string; dot: string; ring: string; icon: typeof Leaf }> = {
  diseased: {
    label: "Diseased",
    box: "border-terracotta-500",
    chip: "bg-terracotta-100 text-terracotta-700",
    dot: "bg-terracotta-500",
    ring: "#C8553D",
    icon: AlertTriangle,
  },
  healthy: {
    label: "Healthy",
    box: "border-forest",
    chip: "bg-forest-50 text-forest-900",
    dot: "bg-forest",
    ring: "#2E6B52",
    icon: CheckCircle2,
  },
  unsure: {
    label: "Not sure",
    box: "border-amber-500 border-dashed",
    chip: "bg-amber-100 text-amber-700",
    dot: "bg-amber-500",
    ring: "#E0A23B",
    icon: CircleHelp,
  },
};

const VERDICT_LABEL = { confident: "Confident", likely: "Likely", unsure: "Not sure" } as const;
const VERDICT_HINT = {
  confident: "The model is confident about this leaf.",
  likely: "Probably right; check the other possibilities.",
  unsure: "The model can't decide; treat the possibilities as possibilities.",
} as const;

// small confidence ring (the whole-photo ring without its caption)
function MiniRing({ value, color, size = 52 }: { value: number; color: string; size?: number }) {
  const r = (size - 8) / 2;
  const c = 2 * Math.PI * r;
  return (
    <div
      className="relative shrink-0"
      style={{ width: size, height: size }}
      role="img"
      aria-label={`Confidence ${Math.round(value * 100)} percent`}
    >
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} stroke="#EDE9DD" strokeWidth={6} fill="none" />
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          stroke={color}
          strokeWidth={6}
          strokeLinecap="round"
          fill="none"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - value) }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        />
      </svg>
      <div className="absolute inset-0 grid place-items-center text-xs font-semibold tabular-nums text-forest-900">
        {Math.round(value * 100)}%
      </div>
    </div>
  );
}

const name = (l: LeafItem) => `${l.prediction.crop_name} · ${l.prediction.disease_name}`;

export function LeafResultPanel({ r, preview }: { r: LeafReport; preview?: string }) {
  const [active, setActive] = useState<number | null>(null);
  const s = r.summary;

  // nothing to split: the whole-photo answer explains itself (out of scope, or no leaf found)
  if (s.note === "out_of_scope" || s.note === "no_leaves") {
    return (
      <div className="space-y-3">
        {s.note === "no_leaves" && (
          <p className="rounded-xl bg-amber-100 px-4 py-3 text-sm text-amber-700" role="status">
            The leaf finder found no separate leaves in this photo, so here is the answer for the whole photo.
          </p>
        )}
        <ResultPanel
          r={{
            ...r.whole,
            truth: r.whole.truth ?? r.truth,
            correct: r.whole.correct ?? (r.truth ? r.whole.prediction.label === r.truth.label : undefined),
          }}
          preview={preview}
        />
      </div>
    );
  }

  const tone = s.diseased > 0 ? "terracotta" : s.unsure > 0 ? "amber" : "forest";
  const Icon = s.diseased > 0 ? AlertTriangle : s.unsure > 0 ? CircleHelp : CheckCircle2;
  const headline =
    s.diseased > 0
      ? s.n_leaves === 1
        ? "The leaf looks diseased"
        : `${s.diseased} of ${s.n_leaves} leaves look diseased`
      : s.unsure > 0
        ? s.n_leaves === 1
          ? "No diseased leaf found; the leaf is unclear"
          : `No diseased leaf found, ${s.unsure} of ${s.n_leaves} unclear`
        : s.n_leaves === 1
          ? "The leaf looks healthy"
          : `All ${s.n_leaves} leaves look healthy`;
  const recall = r.detector.test_recall;
  const agree = r.truth ? r.leaves.filter((l) => l.prediction.label === r.truth!.label).length : null;
  const wholeRight = r.truth ? r.whole.prediction.label === r.truth.label : null;

  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }} className="space-y-3">
      {/* one card: what the photo really shows (test images), then the photo with one numbered box per leaf */}
      <div className="card overflow-hidden">
        <TruthStrip truth={r.truth} />
        <div className="p-3">
        <div className="relative mx-auto w-fit max-w-full">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          {preview && (
            <img src={preview} alt="Photo with each found leaf outlined" className="block max-h-[230px] w-auto max-w-full rounded-lg" />
          )}
          {r.leaves.map((l) => {
            const st = STATUS[l.status];
            const [x1, y1, x2, y2] = l.box;
            const on = active === l.id;
            return (
              <button
                key={l.id}
                type="button"
                aria-label={`Leaf ${l.id}: ${st.label}, ${name(l)}`}
                onMouseEnter={() => setActive(l.id)}
                onMouseLeave={() => setActive(null)}
                onFocus={() => setActive(l.id)}
                onBlur={() => setActive(null)}
                onClick={() => document.getElementById(`leaf-row-${l.id}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" })}
                className={cn(
                  "absolute rounded-md border-2 transition",
                  st.box,
                  on ? "bg-white/20 shadow-[0_0_0_2px_rgba(255,255,255,0.9)]" : active !== null && "opacity-40",
                )}
                style={{ left: `${x1 * 100}%`, top: `${y1 * 100}%`, width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%` }}
              >
                <span
                  className={cn(
                    "absolute -left-0.5 -top-0.5 grid h-5 min-w-5 place-items-center rounded-br-md rounded-tl-md px-1 text-[11px] font-semibold text-white",
                    st.dot,
                  )}
                >
                  {l.id}
                </span>
              </button>
            );
          })}
        </div>
        <div className="mt-2 flex flex-wrap items-center justify-center gap-3 text-xs text-ink-500" aria-hidden>
          {(["diseased", "healthy", "unsure"] as LeafStatus[]).map((k) => (
            <span key={k} className="inline-flex items-center gap-1.5">
              <span className={cn("h-2.5 w-2.5 rounded-sm", STATUS[k].dot)} />
              {STATUS[k].label} ({s[k]})
            </span>
          ))}
        </div>
        </div>
      </div>

      <div
        className={cn(
          "flex items-start gap-3 rounded-xl px-4 py-3 ring-1",
          tone === "terracotta" && "bg-terracotta-100 text-terracotta-700 ring-terracotta-300/50",
          tone === "amber" && "bg-amber-100 text-amber-700 ring-amber-500/30",
          tone === "forest" && "bg-forest-50 text-forest-900 ring-forest-100",
        )}
        role="status"
      >
        <Icon className="mt-0.5 h-5 w-5 shrink-0" />
        <div className="text-sm">
          <p className="font-semibold">{headline}</p>
          {s.diseases.length > 0 && (
            <p className="mt-0.5 opacity-90">
              {s.diseases.map((d, i) => (
                <span key={d.label}>
                  {i > 0 && "; "}
                  <b>
                    {d.crop_name} · {d.disease_name}
                  </b>{" "}
                  (leaf {d.leaves.join(", ")})
                </span>
              ))}
            </p>
          )}
          {agree !== null && (
            <p className="mt-1 text-xs opacity-80">
              {s.n_leaves === 1 ? (agree ? "The leaf agrees" : "The leaf does not agree") : `${agree} of ${s.n_leaves} leaves agree`} with
              the ground truth ({r.truth!.crop_name} · {r.truth!.disease_name}); labels exist for the whole photo only, not for each leaf.
            </p>
          )}
        </div>
      </div>

      {/* one card per leaf: the same answer as the whole-photo result, in small */}
      <ol className="card divide-y divide-cream-200 p-0">
        {r.leaves.map((l) => {
          const st = STATUS[l.status];
          const SIcon = st.icon;
          return (
            <li
              key={l.id}
              id={`leaf-row-${l.id}`}
              onMouseEnter={() => setActive(l.id)}
              onMouseLeave={() => setActive(null)}
              className={cn("px-4 py-3 text-sm transition", active === l.id && "bg-cream-100")}
            >
              <div className="flex items-center gap-3">
                <span
                  className={cn("grid h-6 w-6 shrink-0 place-items-center self-start rounded-md text-xs font-semibold text-white", st.dot)}
                >
                  {l.id}
                </span>
                <MiniRing value={l.confidence} color={st.ring} />
                <div className="min-w-0 flex-1">
                  <p className="text-[10px] uppercase tracking-wider text-ink-400">Prediction</p>
                  <p className="truncate font-display text-lg leading-tight text-forest-900">{l.prediction.disease_name}</p>
                  <div className="mt-1 flex flex-wrap gap-1">
                    <span className="chip border-forest-100 bg-forest-50 text-forest">
                      <Leaf className="h-3 w-3" /> {l.prediction.crop_name}
                    </span>
                    <span className={cn("chip border-transparent", st.chip)}>
                      <SIcon className="h-3 w-3" /> {st.label}
                    </span>
                    <span className="chip border-cream-300 bg-cream-50 text-ink-500" title={VERDICT_HINT[l.verdict]}>
                      {VERDICT_LABEL[l.verdict]}
                    </span>
                  </div>
                </div>
              </div>
              <ul className="mt-2.5 space-y-1.5 pl-9" aria-label={`Leaf ${l.id}: top possibilities`}>
                {l.top.map((t, i) => (
                  <li key={t.label}>
                    <div className="flex items-baseline justify-between gap-3 text-xs">
                      <span className={cn("truncate", i === 0 ? "font-semibold text-forest-900" : "text-ink-500")}>
                        {t.crop_name}: {t.disease_name}
                      </span>
                      <span className="tabular-nums text-ink-400">{pct(t.prob, 1)}</span>
                    </div>
                    <div className="mt-0.5 h-1 overflow-hidden rounded-full bg-cream-200">
                      <motion.div
                        className={cn("h-full rounded-full", i === 0 ? "bg-forest-500" : "bg-leaf-300")}
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.max(1, t.prob * 100)}%` }}
                        transition={{ duration: 0.6, delay: 0.05 * i }}
                      />
                    </div>
                  </li>
                ))}
              </ul>
              {l.lookalike && (
                <p className="mt-2 pl-9 text-xs leading-relaxed text-ink-500">
                  <b>Could also be {l.lookalike.other.disease_name.toLowerCase()}</b> (they look alike).{" "}
                  {l.prediction.disease_name}: {l.lookalike.look_for[l.prediction.label]} {l.lookalike.other.disease_name}:{" "}
                  {l.lookalike.look_for[l.lookalike.other.label]}
                </p>
              )}
              {l.status === "diseased" && l.advice && <p className="mt-2 pl-9 text-xs text-ink-500">{l.advice.advice}</p>}
            </li>
          );
        })}
      </ol>

      <p className="flex items-start gap-2 px-1 text-xs text-ink-400">
        <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        <span>
          The leaf finder spots about {recall ? pct(recall) : "three in four"} of leaves in field test photos; leaves it misses are not
          checked.
          {r.leaf_model && <> Leaves checked by {r.leaf_model.name}.</>} Whole-photo answer: {r.whole.prediction.crop_name} ·{" "}
          {r.whole.prediction.disease_name} ({pct(r.whole.confidence)}).
          {wholeRight !== null && <> {wholeRight ? "It matches the ground truth." : "It does not match the ground truth."}</>}
        </span>
      </p>
    </motion.div>
  );
}
