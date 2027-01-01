import { readFileSync } from "node:fs";
import path from "node:path";
import Link from "next/link";
import type { ReactNode } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { cn } from "@/lib/cn";

// Under the Hood: every tab is a Markdown file in the repo (web/content/hood/*.md, figures in web/public/under-the-hood/),
// rendered at build time. Nothing is fetched from the backend or recomputed: edit the file and rebuild the site.
export const HOOD_TABS = [
  { slug: "overview", href: "/under-the-hood", label: "Overview" },
  { slug: "architectures", href: "/under-the-hood/architectures", label: "Architectures" },
  { slug: "weights", href: "/under-the-hood/weights", label: "Inside the weights" },
  { slug: "why", href: "/under-the-hood/why", label: "Why 80% on field photos?" },
] as const;
export type HoodSlug = (typeof HOOD_TABS)[number]["slug"];

export function HoodPage({ slug, children }: { slug: HoodSlug; children?: ReactNode }) {
  const md = readFileSync(path.join(process.cwd(), "content", "hood", `${slug}.md`), "utf-8");
  return (
    <div className="space-y-6">
      <header className="space-y-4">
        <p className="label">Under the Hood</p>
        <nav className="inline-flex flex-wrap gap-1 rounded-xl bg-cream-200 p-1" aria-label="Under the Hood sections">
          {HOOD_TABS.map((t) => (
            <Link
              key={t.slug}
              href={t.href}
              aria-current={t.slug === slug ? "page" : undefined}
              className={cn(
                "rounded-lg px-4 py-1.5 text-sm font-semibold transition",
                t.slug === slug ? "bg-white text-forest-900 shadow-card" : "text-ink-500 hover:text-forest-700",
              )}
            >
              {t.label}
            </Link>
          ))}
        </nav>
      </header>
      <article
        className="prose prose-sm sm:prose-base max-w-none prose-headings:font-display prose-headings:font-normal prose-headings:text-forest-900
          prose-a:text-forest-500 prose-blockquote:not-italic prose-blockquote:font-normal prose-blockquote:rounded-xl prose-blockquote:border-l-4
          prose-blockquote:border-leaf-500 prose-blockquote:bg-leaf-100/60 prose-blockquote:px-5 prose-blockquote:py-1 prose-blockquote:text-ink
          prose-strong:text-ink prose-img:rounded-xl prose-img:border prose-img:border-cream-300/70 prose-img:bg-white
          prose-code:text-forest-700 prose-code:before:content-none prose-code:after:content-none"
      >
        <div className="card px-5 py-6 sm:px-8">
          <Markdown
            remarkPlugins={[remarkGfm]}
            components={{
              // wide tables and diagrams scroll on their own on phones instead of stretching the page
              table: (props) => (
                <div className="not-prose -mx-1 my-6 overflow-x-auto px-1">
                  <table className="w-full min-w-[520px] border-collapse text-sm [&_td]:border-b [&_td]:border-cream-200 [&_td]:px-3 [&_td]:py-2 [&_th]:bg-cream-200 [&_th]:px-3 [&_th]:py-2 [&_th]:text-left [&_th]:font-display [&_th]:font-normal [&_th]:text-forest-900" {...props} />
                </div>
              ),
              img: ({ src, alt }) =>
                typeof src === "string" && src.endsWith(".svg") ? (
                  <span className="not-prose my-4 block overflow-x-auto rounded-xl border border-cream-300/70 bg-white p-2">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={src} alt={alt || ""} className="h-auto max-w-none sm:w-full sm:max-w-full" loading="lazy" />
                  </span>
                ) : (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={src as string} alt={alt || ""} loading="lazy" />
                ),
            }}
          >
            {md}
          </Markdown>
        </div>
      </article>
      {children}
    </div>
  );
}
