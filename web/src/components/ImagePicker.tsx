"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, ChevronLeft, ChevronRight, Database, ImageUp, Loader2, X } from "lucide-react";
import { api, GalleryImage, GalleryPage, SOURCE_NAMES, titleCase } from "@/lib/api";
import { cn } from "@/lib/cn";

export type Picked =
  | { kind: "upload"; file: File; preview: string }
  | { kind: "gallery"; image: GalleryImage; preview: string };

export function ImagePicker({ value, onChange }: { value: Picked | null; onChange: (p: Picked | null) => void }) {
  const [tab, setTab] = useState<"upload" | "gallery">("upload");
  // no test images are shipped: the tab shows only if the user built models/gallery with scripts/build_gallery.py
  const [hasGallery, setHasGallery] = useState(false);
  useEffect(() => {
    api.health().then((h) => setHasGallery(h.gallery_images > 0)).catch(() => {});
  }, []);
  return (
    <div className="card overflow-hidden">
      <div className="flex items-center justify-between border-b border-cream-300/70 px-4 pt-3">
        <div className="flex gap-1" role="tablist" aria-label="Image source">
          {(
            [
              ["upload", "Upload a photo", "Upload", ImageUp],
              ["gallery", "Choose a test image", "Test images", Database],
            ] as const
          ).filter(([k]) => k === "upload" || hasGallery).map(([k, label, short, Icon]) => (
            <button
              key={k}
              role="tab"
              aria-selected={tab === k}
              aria-label={label}
              title={label}
              onClick={() => setTab(k)}
              className={cn(
                "-mb-px flex items-center gap-2 border-b-2 px-3 pb-2.5 text-sm font-semibold transition",
                tab === k ? "border-forest text-forest" : "border-transparent text-ink-400 hover:text-ink"
              )}
            >
              <Icon className="h-4 w-4" />
              <span>{short}</span>
            </button>
          ))}
        </div>
        {value && (
          <button className="btn-ghost -mt-3 px-2 py-1 text-xs" onClick={() => onChange(null)}>
            <X className="h-3.5 w-3.5" /> Clear
          </button>
        )}
      </div>
      <div className="p-3">{tab === "upload" ? <Upload value={value} onChange={onChange} /> : <Gallery value={value} onChange={onChange} />}</div>
    </div>
  );
}

function Upload({ value, onChange }: { value: Picked | null; onChange: (p: Picked | null) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const camera = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const take = useCallback(
    (f?: File | null) => {
      if (!f) return;
      if (!f.type.startsWith("image/")) return setErr("That isn't an image. Use a JPEG, PNG or WebP photo.");
      if (f.size > 15 * 2 ** 20) return setErr("That photo is over 15 MB. Please use a smaller one.");
      setErr(null);
      onChange({ kind: "upload", file: f, preview: URL.createObjectURL(f) });
    },
    [onChange]
  );

  useEffect(() => {
    const paste = (e: ClipboardEvent) => take(Array.from(e.clipboardData?.files || []).find((f) => f.type.startsWith("image/")));
    window.addEventListener("paste", paste);
    return () => window.removeEventListener("paste", paste);
  }, [take]);

  const showing = value?.kind === "upload" ? value : null;

  return (
    <div>
      <div
        onDragOver={(e) => (e.preventDefault(), setDrag(true))}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => (e.preventDefault(), setDrag(false), take(e.dataTransfer.files?.[0]))}
        className={cn(
          "relative grid min-h-[220px] place-items-center overflow-hidden rounded-xl border-2 border-dashed transition",
          drag ? "border-forest bg-forest-50" : "border-cream-300 bg-cream-50 hover:border-forest-300"
        )}
      >
        {showing ? (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={showing.preview} alt="Your uploaded leaf photo" className="max-h-[240px] w-auto rounded-lg object-contain" />
        ) : (
          <div className="flex flex-col items-center gap-3 px-6 py-6 text-center">
            <span className="grid h-14 w-14 place-items-center rounded-2xl bg-forest-50 text-forest">
              <ImageUp className="h-7 w-7" />
            </span>
            <div>
              <p className="font-display text-lg text-forest-900">Drop a leaf photo here</p>
              <p className="mt-1 text-sm text-ink-400">One leaf, filling most of the frame, in daylight works best. You can also paste an image.</p>
            </div>
          </div>
        )}
      </div>
      <div className="mt-3 flex flex-wrap gap-2">
        <button className="btn-ghost border border-cream-300 bg-white" onClick={() => input.current?.click()}>
          <ImageUp className="h-4 w-4" /> {showing ? "Choose another photo" : "Browse files"}
        </button>
        <button className="btn-ghost border border-cream-300 bg-white sm:hidden" onClick={() => camera.current?.click()}>
          <Camera className="h-4 w-4" /> Take a photo
        </button>
        <input ref={input} type="file" accept="image/*" className="hidden" onChange={(e) => take(e.target.files?.[0])} />
        <input ref={camera} type="file" accept="image/*" capture="environment" className="hidden" onChange={(e) => take(e.target.files?.[0])} />
      </div>
      {err && <p className="mt-3 text-sm text-terracotta-700">{err}</p>}
    </div>
  );
}

function Gallery({ value, onChange }: { value: Picked | null; onChange: (p: Picked | null) => void }) {
  const [source, setSource] = useState("");
  const [crop, setCrop] = useState("");
  const [page, setPage] = useState(1);
  const [data, setData] = useState<GalleryPage | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    api
      .gallery({ source, crop, page, per_page: 8 })
      .then((d) => (setData(d), setErr(null)))
      .catch((e) => setErr(String(e.message || e)))
      .finally(() => setLoading(false));
  }, [source, crop, page]);

  const pages = data ? Math.max(1, Math.ceil(data.total / data.per_page)) : 1;
  const selectedId = value?.kind === "gallery" ? value.image.id : null;

  return (
    <div>
      <div className="flex items-center gap-2">
        <select
          aria-label="Dataset"
          value={source}
          onChange={(e) => (setSource(e.target.value), setPage(1))}
          className="min-w-0 flex-1 rounded-lg border border-cream-300 bg-white px-3 py-2 text-sm"
        >
          <option value="">All datasets</option>
          {data?.facets.sources.map((s) => (
            <option key={s} value={s}>
              {SOURCE_NAMES[s] || s}
            </option>
          ))}
        </select>
        <select
          aria-label="Crop"
          value={crop}
          onChange={(e) => (setCrop(e.target.value), setPage(1))}
          className="min-w-0 flex-1 rounded-lg border border-cream-300 bg-white px-3 py-2 text-sm"
        >
          <option value="">All crops</option>
          {data?.facets.crops.map((c) => (
            <option key={c} value={c}>
              {titleCase(c)}
            </option>
          ))}
        </select>
      </div>

      {err && <p className="mt-4 text-sm text-terracotta-700">Couldn&apos;t load test images: {err}</p>}

      <div className="mx-auto mt-3 grid max-w-[320px] grid-cols-4 gap-2">
        {loading && !data
          ? Array.from({ length: 8 }).map((_, i) => <div key={i} className="skeleton aspect-square" />)
          : data?.images.map((img) => (
              <button
                key={img.id}
                onClick={() => onChange({ kind: "gallery", image: img, preview: api.imageUrl(img) })}
                className={cn(
                  "group relative aspect-square overflow-hidden rounded-lg ring-2 transition",
                  selectedId === img.id ? "ring-forest" : "ring-transparent hover:ring-forest-300"
                )}
                title={`${img.crop_name}: ${img.disease_name} (${SOURCE_NAMES[img.source] || img.source})`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={api.imageUrl(img)} alt={`${img.crop_name} ${img.disease_name}`} loading="lazy" className="h-full w-full object-cover transition group-hover:scale-105" />
                <span className="absolute inset-x-0 bottom-0 truncate bg-gradient-to-t from-black/70 to-transparent px-1.5 pb-1 pt-4 text-left text-[10px] font-medium text-white">
                  {img.crop_name}
                </span>
              </button>
            ))}
      </div>

      <div className="mt-2 flex items-center justify-between">
        <p className="min-w-0 text-[11px] leading-snug text-ink-400">
          {data ? `${data.total} images · ` : ""}labels hidden until you run a model
        </p>
        <div className="flex shrink-0 items-center gap-1">
          {loading && <Loader2 className="h-4 w-4 animate-spin text-ink-300" />}
          <button className="btn-ghost px-2 py-1" disabled={page <= 1} onClick={() => setPage((p) => p - 1)} aria-label="Previous page">
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span className="whitespace-nowrap text-xs text-ink-500">
            {page} / {pages}
          </span>
          <button className="btn-ghost px-2 py-1" disabled={page >= pages} onClick={() => setPage((p) => p + 1)} aria-label="Next page">
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      </div>

    </div>
  );
}
