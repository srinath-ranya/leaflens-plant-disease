"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Layers, Info, Leaf, Menu, ScanSearch, Columns3, X } from "lucide-react";
import { api } from "@/lib/api";
import { cn } from "@/lib/cn";

const NAV = [
  { href: "/", label: "Diagnose", icon: ScanSearch, hint: "Upload a leaf photo" },
  { href: "/compare", label: "Compare models", icon: Columns3, hint: "One photo, every model" },
  { href: "/under-the-hood", label: "Under the Hood", icon: Layers, hint: "Data, models, training, weights" },
  { href: "/about", label: "About & credits", icon: Info, hint: "Scope, datasets, licences" },
];

function BackendStatus() {
  const [s, setS] = useState<"checking" | "ok" | "down">("checking");
  const [n, setN] = useState(0);
  useEffect(() => {
    let alive = true;
    const ping = () =>
      api
        .health()
        .then((h) => alive && (setS(h.status === "ok" ? "ok" : "down"), setN(h.models.length)))
        .catch(() => alive && setS("down"));
    ping();
    const t = setInterval(ping, 30000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);
  const dot = s === "ok" ? "bg-leaf-500" : s === "down" ? "bg-terracotta-500" : "bg-amber-500 animate-pulse";
  const text = s === "ok" ? `Server online · ${n} model${n === 1 ? "" : "s"}` : s === "down" ? "LeafLens isn't running" : "Connecting…";
  return (
    <div className="flex items-center gap-2 text-xs text-cream/80" role="status" aria-live="polite">
      <span className={cn("h-2 w-2 rounded-full", dot)} />
      {text}
    </div>
  );
}

export function Shell({ children }: { children: React.ReactNode }) {
  const path = usePathname();
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [path]);

  const nav = (
    <nav className="flex flex-col gap-1" aria-label="Main">
      {NAV.map(({ href, label, icon: Icon, hint }) => {
        const active = href === "/" ? path === "/" : path.startsWith(href);
        return (
          <Link
            key={href}
            href={href}
            aria-current={active ? "page" : undefined}
            className={cn(
              "group flex items-center gap-3 rounded-xl px-3 py-2.5 transition",
              active ? "bg-cream/12 text-cream" : "text-cream/70 hover:bg-cream/8 hover:text-cream"
            )}
          >
            <Icon className={cn("h-[18px] w-[18px]", active ? "text-leaf-300" : "text-cream/60 group-hover:text-leaf-300")} />
            <span className="flex flex-col leading-tight">
              <span className="text-sm font-semibold">{label}</span>
              <span className="text-[11px] text-cream/50">{hint}</span>
            </span>
          </Link>
        );
      })}
    </nav>
  );

  // desktop: a large wordmark at the top of the sidebar
  const brandLarge = (
    <Link href="/" className="group flex flex-col items-start gap-3" aria-label="LeafLens home">
      <span className="grid h-16 w-16 place-items-center rounded-2xl bg-leaf-500/20 ring-1 ring-leaf-300/40 transition group-hover:bg-leaf-500/30">
        <Leaf className="h-9 w-9 text-leaf-300" />
      </span>
      <span>
        <span className="block font-display text-[44px] leading-none tracking-tight text-cream">
          Leaf<span className="text-leaf-300">Lens</span>
        </span>
        <span className="mt-2 block text-sm text-cream/70">Plant disease detection</span>
      </span>
    </Link>
  );

  const brand = (
    <Link href="/" className="flex items-center gap-2.5">
      <span className="grid h-9 w-9 place-items-center rounded-xl bg-leaf-500/20 ring-1 ring-leaf-300/40">
        <Leaf className="h-5 w-5 text-leaf-300" />
      </span>
      <span className="leading-tight">
        <span className="block font-display text-lg text-cream">LeafLens</span>
        <span className="block text-[11px] text-cream/60">Plant disease detection</span>
      </span>
    </Link>
  );

  return (
    <div className="min-h-screen lg:grid lg:grid-cols-[260px_1fr]">
      {/* desktop sidebar */}
      <aside className="sticky top-0 hidden h-screen flex-col bg-forest-900 p-5 lg:flex">
        <div className="pt-2">{brandLarge}</div>
        {/* menu in the middle of the sidebar */}
        <div className="flex flex-1 flex-col justify-center py-6">{nav}</div>
        <div className="space-y-3 border-t border-cream/10 pt-4">
          <BackendStatus />
          <p className="text-[11px] leading-relaxed text-cream/45">
            <span className="text-cream/70">Capstone for AI Masterclass Cohort 6</span>
            <br />
            <span className="text-cream/70">Dr. Srinath Ranya and Ayush Kabra</span>
            <br />
            Not a substitute for an agronomist.
          </p>
        </div>
      </aside>

      {/* mobile top bar */}
      <header className="sticky top-0 z-30 flex items-center justify-between bg-forest-900 px-4 py-3 lg:hidden">
        {brand}
        <button className="rounded-lg p-2 text-cream" onClick={() => setOpen((o) => !o)} aria-label={open ? "Close menu" : "Open menu"} aria-expanded={open}>
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </header>
      {open && (
        <div className="sticky top-[60px] z-20 space-y-4 bg-forest-900 px-4 pb-5 lg:hidden">
          {nav}
          <BackendStatus />
        </div>
      )}

      <main id="main" className="leaf-grid min-w-0">
        <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-10 lg:pb-4 lg:pt-8">{children}</div>
      </main>
    </div>
  );
}
