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

export type EvidenceResult = {
  status: string;
  verdict: string;
  message: string;
  claims: string[];
  sources: Array<{
    claim: string;
    url: string;
    title: string;
    publisher: string;
    publisher_site: string;
    publication_date: string;
    rating: string;
  }>;
};

export type ClaimExtractionResult = {
  status: string;
  provider: "llm" | "fallback";
  claims: string[];
  message: string;
};

export type EvidenceVerificationResult = {
  status: string;
  claim_provider: string;
  message: string;
  claims: Array<{
    claim: string;
    status: string;
    verdict: string;
    message: string;
    sources: EvidenceResult["sources"];
    synthesis: {
      status: string;
      verdict: string;
      summary: string;
      source_urls: string[];
    };
  }>;
};

export type ClaimReportResult = {
  overall_assessment: string;
  human_review_required: boolean;
  claim_provider: string;
  message: string;
  claims: Array<{
    claim_id: string;
    text: string;
    verdict: string;
    support_score: number;
    contradiction_score: number;
    evidence: Array<EvidenceResult["sources"][number] & {
      source_id: string;
      evidence_rank?: number;
      passage?: string;
      passage_available?: boolean;
    }>;
  }>;
  evidence_graph: {
    nodes: Array<Record<string, string | boolean>>;
    edges: Array<{ from: string; to: string; relation: string }>;
  };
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

export async function analyzeUrlArticle(url: string): Promise<PredictionResult> {
  const response = await fetch(`${API_URL}/api/v1/analyze/url`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url, explain: true, language: "auto" }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "The URL analysis request failed.");
  }
  return response.json();
}

export async function searchEvidence(claim: string): Promise<EvidenceResult> {
  const response = await fetch(`${API_URL}/api/v1/evidence/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ claim }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "The evidence request failed.");
  }
  return response.json();
}

export async function extractClaims(text: string): Promise<ClaimExtractionResult> {
  const response = await fetch(`${API_URL}/api/v1/evidence/claims`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, limit: 5 }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "The claim extraction request failed.");
  }
  return response.json();
}

export async function verifyEvidence(text: string): Promise<EvidenceVerificationResult> {
  const response = await fetch(`${API_URL}/api/v1/evidence/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, limit: 5 }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "The evidence verification request failed.");
  }
  return response.json();
}

export async function getClaimReport(text: string): Promise<ClaimReportResult> {
  const response = await fetch(`${API_URL}/api/v1/evidence/report`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, limit: 5 }),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "The claim report request failed.");
  }
  return response.json();
}
