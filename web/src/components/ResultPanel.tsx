"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { AlertTriangle, CheckCircle2, CircleHelp, Flame, Images, Leaf, ShieldAlert, Sparkles, Tag, XCircle } from "lucide-react";
import { ClassInfo, Prediction, pct, SOURCE_NAMES, titleCase } from "@/lib/api";
import { cn } from "@/lib/cn";

const VERDICT = {
  confident: { title: "Confident", tone: "forest", icon: CheckCircle2, text: "The model is confident about this result." },
  likely: {
    title: "Likely, check the alternatives",
    tone: "amber",
    icon: CircleHelp,
    text: "Probably right, but look at the other possibilities below.",
  },
  unsure: {
    title: "Not sure",
    tone: "amber",
    icon: AlertTriangle,
    text: "The model can't decide. Treat the top answers as possibilities, not a diagnosis.",
  },
  out_of_scope: { title: "Not a leaf we studied", tone: "terracotta", icon: ShieldAlert, text: "" },
} as const;

const TONE = {
  forest: "bg-forest-50 text-forest-900 ring-forest-100",
  amber: "bg-amber-100 text-amber-700 ring-amber-500/30",
  terracotta: "bg-terracotta-100 text-terracotta-700 ring-terracotta-300/50",
};

export function ConfidenceRing({ value, tone = "forest", size = 112 }: { value: number; tone?: keyof typeof TONE; size?: number }) {
  const r = (size - 12) / 2;
  const c = 2 * Math.PI * r;
  const color = tone === "forest" ? "#2E6B52" : tone === "amber" ? "#E0A23B" : "#C8553D";
  return (
    <div className="relative" style={{ width: size, height: size }} role="img" aria-label={`Confidence ${Math.round(value * 100)} percent`}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={r} stroke="#EDE9DD" strokeWidth={10} fill="none" />
        <motion.circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          stroke={color}
          strokeWidth={10}
          strokeLinecap="round"
          fill="none"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - value) }}
          transition={{ duration: 0.9, ease: "easeOut" }}
        />
      </svg>
      <div className="absolute inset-0 grid place-items-center text-center">
        <div>
          <div className={cn("font-display text-forest-900", size < 90 ? "text-lg" : "text-2xl")}>{Math.round(value * 100)}%</div>
          {size >= 90 && <div className="text-[10px] uppercase tracking-wider text-ink-400">confidence</div>}
        </div>
      </div>
    </div>
  );
}

// the known label of a test image: a slim strip at the top of the result card, so answers can be checked against it
export function TruthStrip({ truth }: { truth?: ClassInfo & { source: string } }) {
  if (!truth) return null;
  return (
    <div className="flex items-center gap-2.5 border-b border-cream-200 bg-cream-50 px-4 py-2.5" role="note">
      <Tag className="h-4 w-4 shrink-0 text-ink-400" />
      <p className="min-w-0 flex-1 truncate text-sm">
        <span className="mr-1.5 text-[10px] font-semibold uppercase tracking-wider text-ink-400">Ground truth</span>
        <b className="font-semibold text-forest-900">
          {truth.crop_name} · {truth.disease_name}
        </b>
        <span className="text-ink-400"> · {SOURCE_NAMES[truth.source] || truth.source}</span>
      </p>
      <span className={cn("chip shrink-0 border-transparent", truth.healthy ? "bg-forest-50 text-forest-900" : "bg-terracotta-100 text-terracotta-700")}>
        {truth.healthy ? "Healthy" : "Diseased"}
      </span>
    </div>
  );
}

// the photo, with the heatmap one click away
function Photo({ r, preview, out }: { r: Prediction; preview?: string; out: boolean }) {
  const [heat, setHeat] = useState(false);
  const canHeat = !!r.heatmap && !out;
  if (!preview && !canHeat) return null;
  const showHeat = canHeat && (heat || !preview);
  return (
    <div>
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={showHeat ? r.heatmap : preview}
        alt={showHeat ? "Heatmap of the image regions that drove the prediction" : "The photo that was checked"}
        className="mx-auto block max-h-[190px] w-auto max-w-full rounded-lg object-contain"
      />
      {canHeat && preview && (
        <button className="mt-1.5 w-full text-center text-xs font-semibold text-forest hover:underline" onClick={() => setHeat((h) => !h)}>
          {heat ? "Show photo" : "Where the model looked"}
        </button>
      )}
      {showHeat && (
        <p className="mt-1 text-center text-[10px] leading-snug text-ink-400">
          Brighter = more important{r.heatmap_kind === "cam_approx" || r.heatmap_kind === "cam_tokens" ? " (approximate)" : ""}; centre square shown.
        </p>
      )}
    </div>
  );
}

const LEVEL_TONE = {
  close: "bg-forest-50 text-forest-900",
  similar: "bg-leaf-100 text-leaf-700",
  loose: "bg-amber-100 text-amber-700",
  unlike: "bg-terracotta-100 text-terracotta-700",
} as const;

// the model answers with the disease of the training photos the photo most resembles; say which, and how often
// answers with a match this close were right on the field test photos
function SupportCard({ r }: { r: Prediction }) {
  const s = r.support!;
  const p = r.prediction;
  const split = s.neighbours.length > 1 && s.neighbours[0].count < 0.8 * s.k;
  const wrongTruth = r.truth && r.correct === false && s.closest_truth != null;
  return (
    <div className="card p-4">
      <p className="label mb-2 flex items-center gap-1.5">
        <Images className="h-3.5 w-3.5" /> Compared with the training photos
      </p>
      <div className="flex flex-wrap items-center gap-2 text-sm">
        <span className={cn("chip border-transparent font-semibold", LEVEL_TONE[s.level])}>{s.level_name}</span>
        <span className="text-ink-500">
          closest training photo of {p.crop_name.toLowerCase()} {p.healthy ? "healthy" : p.disease_name.toLowerCase()}: similarity <b>{s.closest_answer.toFixed(2)}</b>
        </span>
      </div>
      <p className="mt-2 text-xs leading-relaxed text-ink-500">
        The model answers with the disease of the training photos your photo most resembles. Its {s.k} most similar training photos show{" "}
        {s.neighbours.map((n, i) => (
          <span key={n.label}>
            {i > 0 && (i === s.neighbours.length - 1 ? " and " : ", ")}
            <b>
              {n.count} × {n.crop_name.toLowerCase()} {n.healthy ? "healthy" : n.disease_name.toLowerCase()}
            </b>
          </span>
        ))}
        . On field test photos, answers with a match this close were right <b>{pct(s.test_acc)}</b> of the time ({s.test_n} photos).
        {split && " The closest photos are split between diseases, so check the alternatives."}
        {s.level === "unlike" && " No training photo of this disease looks much like yours, so treat the answer with care."}
      </p>
      {wrongTruth && (
        <p className="mt-2 rounded-lg bg-cream-50 px-3 py-2 text-xs leading-relaxed text-ink-500">
          Why it went wrong: the closest training photo of the true disease, {r.truth!.disease_name.toLowerCase()}, has similarity only{" "}
          <b>{s.closest_truth!.toFixed(2)}</b>, against <b>{s.closest_answer.toFixed(2)}</b> for {p.healthy ? "healthy" : p.disease_name.toLowerCase()}. The model has
          no training photo of the right disease that looks like this one. <a href="/under-the-hood/why" className="font-semibold text-forest hover:underline">Why 80%?</a>
        </p>
      )}
    </div>
  );
}

const VERDICT_SHORT = {
  confident: "The model is confident.",
  likely: "Probably right; check the alternatives.",
  unsure: "The model can't decide; treat these as possibilities.",
  out_of_scope: "",
} as const;

export function ResultPanel({ r, preview, compact = false }: { r: Prediction; preview?: string; compact?: boolean }) {
  const v = VERDICT[r.verdict];
  const Icon = v.icon;
  const out = r.verdict === "out_of_scope";
  const p = r.prediction;
  // the Compare page shows the photo and ground truth once, above all models
  const truth = compact ? undefined : r.truth;

  return (
    <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }} className={cn("space-y-3", compact && "space-y-4")}>
      {out && (
        <div className={cn("flex items-start gap-3 rounded-xl p-4 ring-1", TONE[v.tone])} role="status">
          <Icon className="mt-0.5 h-5 w-5 shrink-0" />
          <div className="text-sm">
            <p className="font-semibold">{v.title}</p>
            <p className="mt-0.5 opacity-90">
              This photo doesn&apos;t look like the leaves this model was trained on. It only knows{" "}
              <b>{r.studied_crops.map(titleCase).join(", ")}</b>. Try a close-up of a single leaf of one of these crops.
            </p>
          </div>
        </div>
      )}

      {/* one card: ground truth (test images), then the photo beside the prediction */}
      <div className="card overflow-hidden">
        <TruthStrip truth={truth} />
        <div className={cn("grid items-center gap-4 p-4", !compact && preview && "sm:grid-cols-[minmax(0,0.8fr)_minmax(0,1fr)]")}>
          {!compact && <Photo r={r} preview={preview} out={out} />}
          <div className="min-w-0">
            <p className="label">{out ? "Closest match (not reliable)" : "Prediction"}</p>
            <p className={cn("mt-0.5 font-display text-2xl leading-tight text-forest-900", out && "text-ink-300 line-through decoration-1")}>
              {p.disease_name}
            </p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              <span className="chip border-forest-100 bg-forest-50 text-forest">
                <Leaf className="h-3 w-3" /> {p.crop_name}
              </span>
              {!p.healthy && !out && (
                <span className="chip border-terracotta-100 bg-terracotta-100/60 text-terracotta-700">
                  <Flame className="h-3 w-3" /> Disease
                </span>
              )}
              <span className="chip border-cream-300 bg-cream-50 text-ink-500" title="Detected from the image; used to calibrate the confidence">
                {r.photo_type.label === "field" ? "Field photo" : "Lab-style photo"}
              </span>
              {r.crop_given && (
                <span className="chip border-cream-300 bg-cream-50 text-ink-500" title="You chose the crop, so only its diseases were considered">
                  Your crop: {titleCase(r.crop_given)}
                </span>
              )}
              {r.crop_ignored && (
                <span className="chip border-cream-300 bg-cream-50 text-ink-500" title="This model has not studied that crop, so it decided the crop itself">
                  {titleCase(r.crop_ignored)} not studied by this model
                </span>
              )}
            </div>
            {!out && (
              <div className={cn("mt-3 flex items-center gap-3 rounded-xl px-2 py-1.5 ring-1", TONE[v.tone])} role="status">
                <ConfidenceRing value={r.confidence} tone={v.tone} size={64} />
                <div className="min-w-0 text-xs">
                  <p className="flex items-center gap-1 font-semibold">
                    <Icon className="h-3.5 w-3.5" /> {v.title}
                  </p>
                  <p className="mt-0.5 opacity-90">{VERDICT_SHORT[r.verdict]}</p>
                </div>
              </div>
            )}
          </div>
        </div>
        {r.truth && (
          <div
            className={cn(
              "flex items-center gap-2 border-t px-4 py-2 text-sm",
              r.correct ? "border-leaf-100 bg-leaf-100 text-leaf-700" : "border-terracotta-100 bg-terracotta-100 text-terracotta-700",
            )}
          >
            {r.correct ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <XCircle className="h-4 w-4 shrink-0" />}
            <span>
              {r.correct ? (
                "Right: the prediction matches the ground truth."
              ) : (
                <>
                  Wrong: the ground truth is{" "}
                  <b>
                    {r.truth.crop_name}: {r.truth.disease_name}
                  </b>
                  .
                </>
              )}
            </span>
          </div>
        )}
      </div>

      {/* alternatives */}
      <div className="card px-4 py-3">
        <p className="label mb-2">{out ? "What the model would have guessed" : "Top possibilities"}</p>
        <ul className="space-y-2">
          {(compact || out ? r.top : r.top.slice(0, 3)).map((t, i) => (
            <li key={t.label}>
              <div className="flex items-baseline justify-between gap-3 text-sm">
                <span className={cn("truncate", i === 0 ? "font-semibold text-forest-900" : "text-ink-500")}>
                  {t.crop_name}: {t.disease_name}
                </span>
                <span className="tabular-nums text-ink-400">{pct(t.prob, 1)}</span>
              </div>
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-cream-200">
                <motion.div
                  className={cn("h-full rounded-full", out ? "bg-ink-300" : i === 0 ? "bg-forest-500" : "bg-leaf-300")}
                  initial={{ width: 0 }}
                  animate={{ width: `${Math.max(1, t.prob * 100)}%` }}
                  transition={{ duration: 0.7, delay: 0.1 + i * 0.05 }}
                />
              </div>
            </li>
          ))}
        </ul>
        {!out && r.reliability && !compact && (
          <p className="mt-3 text-xs leading-relaxed text-ink-500">
            <Sparkles className="mr-1 inline h-3.5 w-3.5 text-amber-500" />
            On our test set, when this model predicts a <b>{p.crop_name.toLowerCase()}</b> result on a{" "}
            {r.photo_type.label === "field" ? "field" : "lab-style"} photo, it is right <b>{pct(r.reliability.precision)}</b> of the time (
            {r.reliability.n.toLocaleString()} images).
          </p>
        )}
      </div>

      {/* how the photo compares with the training photos */}
      {r.support && !out && !compact && <SupportCard r={r} />}

      {/* look-alike pair: the two best answers are diseases that are easy to confuse on field photos */}
      {r.lookalike && !out && !compact && (
        <div className="card border-l-4 border-l-amber-400 p-4">
          <p className="label mb-1 flex items-center gap-1.5">
            <CircleHelp className="h-3.5 w-3.5" /> Could also be {r.lookalike.other.disease_name.toLowerCase()} ({pct(r.lookalike.other.prob)})
          </p>
          <p className="text-xs text-ink-400">These two look alike in photos. Check the leaf for:</p>
          <dl className="mt-2 space-y-2 text-sm">
            {[p, r.lookalike.other].map((t) => (
              <div key={t.label}>
                <dt className="font-semibold text-forest-900">{t.disease_name}</dt>
                <dd className="leading-relaxed text-ink-500">{r.lookalike?.look_for[t.label] ?? ""}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {/* advice */}
      {r.advice && !out && !compact && (
        <div className="card border-l-4 border-l-leaf-500 p-4">
          <p className="label mb-1">What to do</p>
          <p className="text-sm leading-relaxed text-ink-500">{r.advice.advice}</p>
          <p className="mt-2 text-[11px] text-ink-300">
            General guidance only. Confirm with your local agricultural extension office (KVK) before acting.
          </p>
        </div>
      )}

      <p className="text-right text-[11px] text-ink-300">
        {r.model.name} · {r.latency_ms} ms
      </p>
    </motion.div>
  );
}
