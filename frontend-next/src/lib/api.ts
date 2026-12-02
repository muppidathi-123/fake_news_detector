export type PredictionResult = {
  analysis_id: number;
  label: "likely_fake" | "likely_reliable" | "inconclusive";
  confidence: number;
  probabilities: { fake: number; reliable: number };
  explanation: Array<{ token: string; weight: number; direction: string }>;
  explainability: Record<string, { status: string; items: Array<{ token: string; weight: number; direction: string }> }>;
  disclaimer: string;
  model: { name: string; version: string };
};

const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export async function analyzeArticle(input: {
  text: string;
  headline?: string;
}): Promise<PredictionResult> {
  const response = await fetch(`${API_URL}/api/v1/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...input, explain: true, language: "auto" }),
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "The analysis request failed.");
  }
  return response.json();
}
