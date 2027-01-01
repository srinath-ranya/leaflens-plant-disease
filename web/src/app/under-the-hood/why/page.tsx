import { readFileSync } from "node:fs";
import path from "node:path";
import { HoodPage } from "@/components/HoodPage";
import { WhyExamples, type WhyExample } from "@/components/WhyExamples";

export const metadata = { title: "Why 80% on field photos? · LeafLens" };

// the examples come from scripts/explain_test_errors.py
export default function Why() {
  const data = JSON.parse(readFileSync(path.join(process.cwd(), "content", "hood", "why-examples.json"), "utf-8")) as { examples: WhyExample[] };
  return (
    <HoodPage slug="why">
      <WhyExamples examples={data.examples} />
    </HoodPage>
  );
}
