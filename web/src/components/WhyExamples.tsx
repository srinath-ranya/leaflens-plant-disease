export type WhyExample = {
  source: string;
  label: string;
  pred: string;
  pred_with_crop: string;
  category: string;
  sim_true: number;
  sim_pred: number;
  n_train_field_true: number;
  n_train_lab_true: number;
};

const KINDS: { name: string; codes: string; why: string }[] = [
  { name: "Look-alike disease", codes: "C", why: "The symptoms are visible, but the training photos of the other disease look more like this photo. There were too few field photos of each to learn the difference." },
  { name: "Wrong crop", codes: "WX", why: "The leaf shape or background looks more like another crop. Naming the crop in the app fixes some of these." },
  { name: "Symptom too small", codes: "RS", why: "The symptom covers only a few pixels at the 224 px the model sees, or the original photo is tiny." },
  { name: "Doubtful label", codes: "L", why: "The photo contradicts its label, or the same photo is in PlantDoc under another label." },
  { name: "Not a leaf photo", codes: "O", why: "A whole plant, a collage, a slide or a drawing, unlike anything in the training photos." },
  { name: "Cotton", codes: "Z", why: "All cotton photos come from one field study, with few photos of the diseases." },
];

const nice = (l: string) => {
  const [crop, d] = l.split("__");
  const c = crop.replace(/_/g, " ");
  return `${c[0].toUpperCase()}${c.slice(1)} · ${d.replace(/_/g, " ")}`;
};

export function WhyExamples({ examples }: { examples: WhyExample[] }) {
  return (
    <section className="space-y-4" aria-label="Examples of wrong test photos">
      <h2 className="font-display text-xl text-forest-900">{examples.length} wrong answers, by cause</h2>
      <div className="grid gap-4 lg:grid-cols-2">
        {KINDS.map((k) => (
          <article key={k.name} className="card space-y-3 p-4">
            <h3 className="text-base font-semibold text-forest-900">{k.name}</h3>
            <p className="text-sm leading-relaxed text-ink-500">{k.why}</p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-ink-400">
                  <tr>
                    <th className="py-1 pr-3 font-semibold">True disease</th>
                    <th className="py-1 pr-3 font-semibold">Model said</th>
                    <th className="py-1 pr-3 text-right font-semibold" title="Similarity of the closest training photo of the true disease">True</th>
                    <th className="py-1 text-right font-semibold" title="Similarity of the closest training photo of the model's answer">Answer</th>
                  </tr>
                </thead>
                <tbody>
                  {examples
                    .filter((e) => k.codes.includes(e.category))
                    .map((e, i) => (
                      <tr key={i} className="border-t border-cream-300/70 align-top">
                        <td className="py-1.5 pr-3 text-forest-900">{nice(e.label)}</td>
                        <td className="py-1.5 pr-3 text-terracotta-700">
                          {nice(e.pred)}
                          {e.pred_with_crop === e.label && <span className="text-forest-700"> (right once the crop is named)</span>}
                        </td>
                        <td className="py-1.5 pr-3 text-right tabular-nums">{e.sim_true.toFixed(2)}</td>
                        <td className="py-1.5 text-right tabular-nums">{e.sim_pred.toFixed(2)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
