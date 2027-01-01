import { ExternalLink } from "lucide-react";

const DATASETS = [
  { name: "PlantVillage", licence: "CC BY-NC-SA 4.0", use: "Lab photos, 14 crops", url: "https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset" },
  { name: "PlantDoc", licence: "CC BY 4.0", use: "Web photos with real backgrounds", url: "https://github.com/pratikkayal/PlantDoc-Dataset" },
  { name: "PlantDoc leaf boxes", licence: "CC BY 4.0", use: "Leaf positions, for finding each leaf", url: "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset" },
  { name: "Paddy Doctor", licence: "CC BY 4.0 at this source", use: "Rice field photos", url: "https://doi.org/10.21227/hz4v-af08" },
  { name: "Cotton Leaf Disease Dataset with Severity Levels", licence: "CC BY 4.0", use: "Cotton field photos", url: "https://doi.org/10.17632/74jsdxtmx2.3" },
];

export default function About() {
  return (
    <div className="max-w-3xl space-y-8">
      <header>
        <p className="label">About & credits</p>
        <h1 className="mt-1 text-3xl sm:text-4xl">What LeafLens can and can&apos;t do</h1>
      </header>

      <section className="card space-y-3 p-6 text-sm leading-relaxed text-ink-500">
        <h2 className="text-xl">Scope</h2>
        <p>
          The models recognise diseases on single-leaf photos of the crops they were trained on: the 14 PlantVillage crops (including tomato, potato,
          maize, apple and grape), rice (Paddy Doctor) and cotton. Anything else (another plant, a whole field, an object) should be flagged as{" "}
          <b>not a leaf we studied</b> rather than guessed.
        </p>
        <p>
          Lab photos on plain backgrounds are almost always right. Real field photos are much harder: about 3 in 4 right on PlantDoc, under half on rice. The
          app tells you this through a calibrated confidence and a “Not sure” verdict instead of hiding it.
        </p>
        <p>This is a student capstone project for learning and research. It is not agronomic advice; confirm any diagnosis with a local expert (KVK).</p>
      </section>

      <section className="card space-y-3 p-6 text-sm leading-relaxed text-ink-500">
        <h2 className="text-xl">How the confidence works</h2>
        <ul className="list-disc space-y-1.5 pl-5">
          <li>The model&apos;s raw probabilities are recalibrated with a temperature fitted per crop and per photo type (lab or field), which the app detects from the image.</li>
          <li>“Confident”, “Likely” and “Not sure” bands come from that calibrated probability. The <a className="underline" href="/under-the-hood">Under the Hood</a> section shows how often each band is right.</li>
          <li>Out-of-scope photos are caught by comparing the image&apos;s features with the training images: if nothing similar was seen in training, the app says so.</li>
          <li>The heatmap shows which parts of the image pushed the model towards its answer.</li>
        </ul>
      </section>

      <section className="card space-y-4 p-6 text-sm leading-relaxed text-ink-500">
        <h2 className="text-xl">Datasets and licences</h2>
        <p>The models learned from these datasets. Their photos are not included; get them from the source:</p>
        <ul className="space-y-2">
          {DATASETS.map((d) => (
            <li key={d.url} className="rounded-xl bg-cream-50 px-4 py-3">
              <a href={d.url} className="inline-flex items-center gap-1 font-semibold text-forest hover:underline" target="_blank" rel="noreferrer">
                {d.name} <ExternalLink className="h-3 w-3" />
              </a>
              <p>
                {d.use} · {d.licence}
              </p>
            </li>
          ))}
        </ul>
        <p>Your photos are processed in memory on your own computer and not stored.</p>
      </section>
    </div>
  );
}
