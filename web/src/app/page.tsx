"use client";

import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Grid2x2Check, Loader2, Microscope, RotateCcw, ScanSearch, Sprout, Square } from "lucide-react";
import { ImagePicker, Picked } from "@/components/ImagePicker";
import { LeafMuncher } from "@/components/LeafMuncher";
import { ModelSelectCompact } from "@/components/ModelSelect";
import { LeafResultPanel } from "@/components/LeafResultPanel";
import { ResultPanel } from "@/components/ResultPanel";
import { api, LeafDetectorInfo, LeafReport, ModelCard, Prediction, shrinkImage, SOURCE_NAMES, titleCase } from "@/lib/api";
import { cn } from "@/lib/cn";

export default function Diagnose() {
  const [models, setModels] = useState<ModelCard[]>([]);
  const [modelId, setModelId] = useState("");
  const [crop, setCrop] = useState(""); // "" = let the model decide; else only that crop's diseases compete
  const [picked, setPicked] = useState<Picked | null>(null);
  const [result, setResult] = useState<Prediction | null>(null);
  const [leafResult, setLeafResult] = useState<LeafReport | null>(null);
  const [detector, setDetector] = useState<LeafDetectorInfo | null>(null);
  const [mode, setMode] = useState<"whole" | "leaves">("whole");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api
      .models()
      .then((r) => (setModels(r.models), setModelId(r.default), setDetector(r.leaf_detector)))
      .catch(() => setErr("Can't reach LeafLens. Check that run_app.py is still running, then refresh."));
  }, []);

  // a new image, model or crop invalidates the old answer
  useEffect(() => (setResult(null), setLeafResult(null)), [picked, modelId, mode, crop]);
  const crops = models.find((m) => m.id === modelId)?.crops ?? [];
  // a crop the newly chosen model does not know falls back to "any crop"
  useEffect(() => {
    if (crop && crops.length && !crops.includes(crop)) setCrop("");
  }, [crops, crop]);

  const run = async () => {
    if (!picked || !modelId) return;
    setBusy(true);
    setErr(null);
    try {
      if (mode === "leaves") {
        // the leaf finder works on larger photos than the classifier needs
        setLeafResult(
          picked.kind === "gallery"
            ? await api.leavesGallery(picked.image.id, modelId, crop)
            : await api.leavesFile(await shrinkImage(picked.file, 1280), modelId, crop),
        );
      } else {
        setResult(
          picked.kind === "gallery"
            ? await api.predictGallery(picked.image.id, modelId, crop)
            : await api.predictFile(await shrinkImage(picked.file), modelId, crop),
        );
      }
      if (window.innerWidth < 1024) setTimeout(() => document.getElementById("result")?.scrollIntoView({ behavior: "smooth" }), 50);
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <header className="flex items-center gap-3 sm:gap-4">
        <LeafMuncher className="h-20 w-24 shrink-0 sm:h-24 sm:w-[120px]" />
        <div>
          <h1 className="text-2xl sm:text-3xl">What&apos;s eating Mr. Leaf?</h1>
          <p className="mt-1 max-w-2xl text-sm text-ink-500">
            Upload a leaf photo, choose a model and press <b>Leaf Health</b>
            <br />
            Photos of other plants or objects are flagged, not guessed
          </p>
        </div>
      </header>

      <div className="grid gap-5 lg:grid-cols-[minmax(0,0.7fr)_minmax(0,1fr)]">
        <section className="space-y-3 lg:self-start" aria-label="Input">
          <ImagePicker value={picked} onChange={setPicked} />
          <div className="card flex flex-col gap-2.5 p-3">
            <div className="grid grid-cols-2 gap-2">
              <ModelSelectCompact models={models} value={modelId} onChange={setModelId} />
              <div className="min-w-0">
                <label htmlFor="crop-c" className="label flex items-center gap-1.5" title="If you know the crop, the answer is limited to its diseases">
                  <Sprout className="h-3.5 w-3.5" /> Crop
                </label>
                <select
                  id="crop-c"
                  value={crop}
                  onChange={(e) => setCrop(e.target.value)}
                  className="mt-1 h-11 w-full truncate rounded-xl border border-cream-300 bg-white pl-2.5 pr-7 text-sm font-medium"
                  disabled={!crops.length}
                  title="If you know the crop, the answer is limited to its diseases"
                >
                  <option value="">Model picks</option>
                  {crops.map((c) => (
                    <option key={c} value={c}>
                      {titleCase(c)}
                    </option>
                  ))}
                </select>
                <p className="mt-1.5 px-0.5 text-xs leading-snug text-ink-400">Know the crop? Select it</p>
              </div>
            </div>
            <div className={cn("grid gap-2", detector && "grid-cols-2")}>
              {detector && (
                <fieldset>
                  <legend className="sr-only">Check the whole photo or each leaf</legend>
                  <div
                    className="grid h-11 grid-cols-2 gap-1 rounded-xl bg-cream-200 p-1"
                    role="radiogroup"
                    aria-label="Check the whole photo or each leaf"
                  >
                    {(
                      [
                        ["whole", "Photo", Square],
                        ["leaves", "Leaves", Grid2x2Check],
                      ] as const
                    ).map(([k, label, I]) => (
                      <button
                        key={k}
                        type="button"
                        role="radio"
                        aria-checked={mode === k}
                        onClick={() => setMode(k)}
                        title={
                          k === "leaves" ? "Find each leaf in a field photo and check it separately" : "One answer for the whole photo"
                        }
                        className={cn(
                          "inline-flex min-w-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg px-2 text-sm transition",
                          mode === k ? "bg-white text-forest-900 shadow-sm" : "text-ink-500 hover:text-forest-900",
                        )}
                      >
                        <I className="h-4 w-4" />
                        {label}
                      </button>
                    ))}
                  </div>
                </fieldset>
              )}
              <button className="btn-primary h-11 w-full min-w-0 whitespace-nowrap px-3 text-base" disabled={!picked || !modelId || busy} onClick={run}>
                {busy ? <Loader2 className="h-5 w-5 animate-spin" /> : <Microscope className="h-5 w-5" />}
                {busy ? "Examining…" : "Leaf Health"}
              </button>
            </div>
          </div>
          {err && (
            <p className="rounded-xl bg-terracotta-100 px-4 py-3 text-sm text-terracotta-700" role="alert">
              {err}
            </p>
          )}
        </section>

        <section
          id="result"
          aria-label="Result"
          aria-live="polite"
          className="lg:sticky lg:top-4 lg:max-h-[calc(100vh-10rem)] lg:self-start lg:overflow-y-auto lg:overscroll-contain lg:rounded-2xl"
        >
          <AnimatePresence mode="wait">
            {busy ? (
              <motion.div
                key="busy"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="card overflow-hidden p-5"
              >
                <div className="relative mx-auto aspect-square max-w-[320px] overflow-hidden rounded-xl bg-cream-200">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  {picked && <img src={picked.preview} alt="" className="h-full w-full object-cover opacity-80" />}
                  <div className="absolute inset-x-0 h-1/3 animate-scan bg-gradient-to-b from-transparent via-leaf-300/40 to-transparent" />
                </div>
                <div className="mt-5 space-y-2">
                  <div className="skeleton h-5 w-2/3" />
                  <div className="skeleton h-4 w-1/2" />
                  <div className="skeleton h-4 w-3/4" />
                </div>
              </motion.div>
            ) : result || leafResult ? (
              <motion.div key="res" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
                {leafResult ? (
                  <LeafResultPanel r={leafResult} preview={picked?.preview} />
                ) : (
                  result && <ResultPanel r={result} preview={picked?.preview} />
                )}
                <button className="btn-ghost mt-3 w-full" onClick={() => (setPicked(null), setResult(null), setLeafResult(null))}>
                  <RotateCcw className="h-4 w-4" /> Check another leaf
                </button>
              </motion.div>
            ) : (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="card grid min-h-[360px] place-items-center p-6 text-center"
              >
                {picked ? (
                  <div className="w-full max-w-sm">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={picked.preview}
                      alt="Selected leaf"
                      className="mx-auto aspect-square w-full max-w-[300px] rounded-xl object-cover shadow-card"
                    />
                    <p className="mt-4 font-display text-lg text-forest-900">Ready when you are</p>
                    <p className="mt-1 text-sm text-ink-400">
                      {picked.kind === "gallery"
                        ? `A ${SOURCE_NAMES[picked.image.source] || picked.image.source} test image. Press Leaf Health to see if the model gets it right.`
                        : "Press Leaf Health."}
                    </p>
                  </div>
                ) : (
                  <div className="max-w-xs">
                    <span className="mx-auto grid h-16 w-16 place-items-center rounded-2xl bg-forest-50 text-forest">
                      <ScanSearch className="h-8 w-8" />
                    </span>
                    <h2 className="mt-4 text-xl">The result appears here</h2>
                    <p className="mt-2 text-sm text-ink-400">Start by uploading a leaf photo.</p>
                  </div>
                )}
              </motion.div>
            )}
          </AnimatePresence>
        </section>
      </div>
    </div>
  );
}
