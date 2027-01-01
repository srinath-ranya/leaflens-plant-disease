"use client";

import { useEffect, useState } from "react";
import { Columns3, Loader2 } from "lucide-react";
import { ImagePicker, Picked } from "@/components/ImagePicker";
import { ResultPanel } from "@/components/ResultPanel";
import { api, Prediction, shrinkImage } from "@/lib/api";

export default function Compare() {
  const [picked, setPicked] = useState<Picked | null>(null);
  const [results, setResults] = useState<Prediction[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [progress, setProgress] = useState("");
  useEffect(() => setResults(null), [picked]);

  const run = async () => {
    if (!picked) return;
    setBusy(true);
    setErr(null);
    try {
      // one model at a time, showing each answer as it arrives: the server keeps only a few models in memory,
      // so calling every model at once would load them all together
      const ms = (await api.models()).models;
      const blob = picked.kind === "upload" ? await shrinkImage(picked.file) : null;
      const out: Prediction[] = [];
      const failed: string[] = [];
      setResults([]);
      for (const [i, m] of ms.entries()) {
        setProgress(`${m.name} (${i + 1} of ${ms.length})`);
        try {
          // a model that fails (e.g. the server restarting) is skipped; the others still run
          out.push(blob ? await api.predictFile(blob, m.id) : await api.predictGallery((picked as { image: { id: string } }).image.id, m.id));
          setResults([...out]);
        } catch {
          failed.push(m.name);
        }
      }
      if (failed.length) setErr(`No answer from: ${failed.join(", ")}. Check that LeafLens is still running, then try again.`);
    } catch (e: unknown) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
      setProgress("");
    }
  };

  return (
    <div className="space-y-6">
      <header>
        <p className="label">Compare models</p>
        <h1 className="mt-1 text-3xl sm:text-4xl">One leaf, every model</h1>
        <p className="mt-2 max-w-2xl text-sm text-ink-500">
          Bigger models are not always better on real field photos. Run the same image through every model we serve and compare the answers and
          their confidence.
        </p>
      </header>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <ImagePicker value={picked} onChange={setPicked} />
        <div className="space-y-3">
          <button className="btn-primary w-full py-4 text-base" disabled={!picked || busy} onClick={run}>
            {busy ? <Loader2 className="h-5 w-5 animate-spin" /> : <Columns3 className="h-5 w-5" />}
            {busy ? "Running every model…" : "Compare all models"}
          </button>
          {busy && progress && <p className="text-xs text-ink-400">Now: {progress}. Models not used recently take a few extra seconds to load.</p>}
          {err && <p className="rounded-xl bg-terracotta-100 px-4 py-3 text-sm text-terracotta-700">{err}</p>}
          {picked && (
            // eslint-disable-next-line @next/next/no-img-element
            <img src={picked.preview} alt="Selected leaf" className="card aspect-square w-full object-cover p-1" />
          )}
        </div>
      </div>
      {results && (
        <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-3">
          {results.map((r) => (
            <div key={r.model.id}>
              <h2 className="mb-2 text-lg">{r.model.name}</h2>
              <ResultPanel r={r} preview={picked?.preview} compact />
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
