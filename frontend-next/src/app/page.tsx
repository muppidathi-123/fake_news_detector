"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { AlertCircle, ArrowRight, CheckCircle2, Info, Loader2, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { z } from "zod";

import { analyzeArticle, analyzeUrlArticle, ClaimExtractionResult, ClaimReportResult, extractClaims, EvidenceResult, EvidenceVerificationResult, getClaimReport, PredictionResult, searchEvidence, verifyEvidence } from "@/lib/api";

const formSchema = z.object({
  headline: z.string().max(500, "Headline must be 500 characters or less").optional(),
  url: z.union([z.literal(""), z.string().url("Enter a valid article URL")]),
  text: z.string().max(20_000),
}).superRefine((values, context) => {
  if (!values.url && values.text.trim().length < 20) {
    context.addIssue({ code: "custom", path: ["text"], message: "Article text must contain at least 20 characters unless a URL is provided" });
  }
});

type FormValues = z.infer<typeof formSchema>;

const samples = {
  "Public transport update": "The city council approved a new public transportation plan on Tuesday. The project will add electric buses, improve bus stops, and reduce waiting times for passengers over the next two years.",
  "Health program announcement": "Researchers at the public university announced that their new community health program will provide free medical screenings and educational workshops for residents throughout the summer.",
  "Sensational claim": "Scientists secretly confirmed that drinking a special liquid completely eliminates the need for sleep, but powerful companies are hiding the discovery from the public to protect their profits.",
};

const colors = ["#60a5fa", "#f87171"];

export default function Home() {
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [evidenceLoading, setEvidenceLoading] = useState(false);
  const [evidence, setEvidence] = useState<EvidenceResult | null>(null);
  const [claimsLoading, setClaimsLoading] = useState(false);
  const [claims, setClaims] = useState<ClaimExtractionResult | null>(null);
  const [selectedClaim, setSelectedClaim] = useState<string | null>(null);
  const [verificationLoading, setVerificationLoading] = useState(false);
  const [verification, setVerification] = useState<EvidenceVerificationResult | null>(null);
  const [claimReport, setClaimReport] = useState<ClaimReportResult | null>(null);
  const [articleText, setArticleText] = useState("");
  const { register, handleSubmit, setValue, formState: { errors } } = useForm<FormValues>({
    resolver: zodResolver(formSchema),
    defaultValues: { headline: "", url: "", text: "" },
  });

  const onSubmit = async (values: FormValues) => {
    setLoading(true);
    setError(null);
    setResult(null);
    setEvidence(null);
    setClaims(null);
    setSelectedClaim(null);
    setVerification(null);
    setClaimReport(null);
    setArticleText(values.text);
    try {
      setResult(values.url ? await analyzeUrlArticle(values.url) : await analyzeArticle(values));
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to reach the API.");
    } finally {
      setLoading(false);
    }
  };

  const onExtractClaims = async () => {
    setClaimsLoading(true);
    setError(null);
    try {
      setClaims(await extractClaims(articleText));
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to extract claims.");
    } finally {
      setClaimsLoading(false);
    }
  };

  const onEvidenceSearch = async (claim: string) => {
    setEvidenceLoading(true);
    setError(null);
    setSelectedClaim(claim);
    try {
      setEvidence(await searchEvidence(claim));
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to retrieve evidence.");
    } finally {
      setEvidenceLoading(false);
    }
  };

  const onVerifyEvidence = async () => {
    setVerificationLoading(true);
    setError(null);
    try {
      setVerification(await verifyEvidence(articleText));
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to verify article evidence.");
    } finally {
      setVerificationLoading(false);
    }
  };

  const onRunClaimReport = async () => {
    setVerificationLoading(true);
    setError(null);
    try {
      setClaimReport(await getClaimReport(articleText));
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to build the claim report.");
    } finally {
      setVerificationLoading(false);
    }
  };

  const probabilityData = result ? [
    { name: "Reliable", value: result.probabilities.reliable },
    { name: "Fake", value: result.probabilities.fake },
  ] : [];

  return (
    <main className="min-h-screen bg-[#070b16] px-5 py-8 text-slate-100 sm:px-8 lg:px-12">
      <div className="mx-auto max-w-7xl">
        <nav className="mb-12 flex items-center justify-between border-b border-white/10 pb-5">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-500/15 p-2 text-blue-300"><ShieldCheck size={22} /></div>
            <div><p className="font-semibold tracking-tight">News signal check</p><p className="text-xs text-slate-500">Credibility analysis workspace</p></div>
          </div>
          <span className="rounded-full border border-emerald-400/20 bg-emerald-400/10 px-3 py-1 text-xs text-emerald-300">MVP · v1 API</span>
        </nav>

        <section className="grid gap-10 lg:grid-cols-[minmax(0,1fr)_360px]">
          <div>
            <div className="mb-8 max-w-2xl">
              <p className="mb-3 text-sm font-medium uppercase tracking-[0.2em] text-blue-300">Analyze news</p>
              <h1 className="text-4xl font-semibold tracking-tight text-white sm:text-5xl">Understand the signal behind a headline.</h1>
              <p className="mt-4 text-lg leading-8 text-slate-400">Review the language patterns a model detects. A prediction is not factual verification.</p>
            </div>

            <form onSubmit={handleSubmit(onSubmit)} className="rounded-2xl border border-white/10 bg-white/[0.04] p-5 shadow-2xl shadow-blue-950/20 sm:p-7">
              <div className="mb-5 flex items-center justify-between gap-4">
                <label className="text-sm font-medium text-slate-200" htmlFor="sample">Try a sample</label>
                <select id="sample" defaultValue="" onChange={(event) => { if (event.target.value) setValue("text", samples[event.target.value as keyof typeof samples]); }} className="max-w-[230px] rounded-lg border border-white/10 bg-slate-900 px-3 py-2 text-sm text-slate-300 outline-none focus:border-blue-400">
                  <option value="">Choose an example</option>
                  {Object.keys(samples).map((sample) => <option key={sample}>{sample}</option>)}
                </select>
              </div>
              <label className="mb-2 block text-sm font-medium text-slate-200" htmlFor="headline">Headline <span className="font-normal text-slate-500">(optional)</span></label>
              <input id="headline" {...register("headline")} placeholder="Paste the article headline" className="mb-5 w-full rounded-xl border border-white/10 bg-slate-950/70 px-4 py-3 text-sm text-white outline-none transition placeholder:text-slate-600 focus:border-blue-400" />
              {errors.headline && <p className="mb-3 text-xs text-rose-300">{errors.headline.message}</p>}
              <label className="mb-2 block text-sm font-medium text-slate-200" htmlFor="url">Article URL <span className="font-normal text-slate-500">(optional)</span></label>
              <input id="url" {...register("url")} placeholder="https://example.com/article" className="mb-5 w-full rounded-xl border border-white/10 bg-slate-950/70 px-4 py-3 text-sm text-white outline-none transition placeholder:text-slate-600 focus:border-blue-400" />
              {errors.url && <p className="mb-3 text-xs text-rose-300">{errors.url.message}</p>}
              <label className="mb-2 block text-sm font-medium text-slate-200" htmlFor="text">Article text</label>
              <textarea id="text" {...register("text")} rows={10} placeholder="Paste at least 20 characters of article text…" className="w-full resize-y rounded-xl border border-white/10 bg-slate-950/70 px-4 py-3 text-sm leading-6 text-white outline-none transition placeholder:text-slate-600 focus:border-blue-400" />
              {errors.text && <p className="mt-2 text-xs text-rose-300">{errors.text.message}</p>}
              <div className="mt-5 flex items-center justify-between gap-4">
                <p className="text-xs text-slate-500">English-first · model assessment only</p>
                <button disabled={loading} className="inline-flex items-center gap-2 rounded-xl bg-blue-500 px-5 py-3 text-sm font-semibold text-white transition hover:bg-blue-400 disabled:cursor-not-allowed disabled:opacity-50">
                  {loading ? <><Loader2 size={16} className="animate-spin" /> Analyzing</> : <>Analyze article <ArrowRight size={16} /></>}
                </button>
              </div>
            </form>

            {error && <div className="mt-5 flex gap-3 rounded-xl border border-rose-400/20 bg-rose-400/10 p-4 text-sm text-rose-200"><AlertCircle className="shrink-0" size={18} /><span>{error}</span></div>}
          </div>

          <aside className="space-y-5">
            <div className="rounded-2xl border border-white/10 bg-white/[0.04] p-5">
              <div className="mb-3 flex items-center gap-2 text-blue-300"><Info size={17} /><p className="text-sm font-semibold">How to read this</p></div>
              <p className="text-sm leading-6 text-slate-400">The classifier identifies patterns learned from its dataset. It does not prove that a claim is true or false.</p>
            </div>
            <div className="rounded-2xl border border-amber-300/15 bg-amber-300/[0.06] p-5">
              <p className="text-sm font-semibold text-amber-200">Evidence verification</p>
              <p className="mt-2 text-sm leading-6 text-amber-100/60">Evidence is checked separately from the model prediction using fact-check reviews.</p>
            </div>
          </aside>
        </section>

        {result && <section className="mt-10 rounded-2xl border border-white/10 bg-white/[0.04] p-5 sm:p-7">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4"><div><p className="text-xs uppercase tracking-[0.2em] text-blue-300">Analysis result</p><h2 className="mt-2 text-2xl font-semibold text-white">{result.label.replaceAll("_", " ")}</h2></div><p className="text-sm text-slate-400">{(result.confidence * 100).toFixed(1)}% model confidence</p></div>
          <div className="grid gap-8 lg:grid-cols-[220px_1fr]">
            <div className="h-52"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={probabilityData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={80} paddingAngle={4}>{probabilityData.map((entry, index) => <Cell key={entry.name} fill={colors[index]} />)}</Pie><Tooltip formatter={(value) => `${(Number(value) * 100).toFixed(1)}%`} /></PieChart></ResponsiveContainer></div>
            <div><h3 className="mb-3 text-sm font-semibold text-slate-200">Influential patterns</h3>{result.explanation.length ? <div className="grid gap-2 sm:grid-cols-2">{result.explanation.slice(0, 10).map((item) => <div key={`${item.token}-${item.weight}`} className="flex items-center justify-between rounded-lg bg-slate-950/60 px-3 py-2 text-sm"><span className="text-slate-300">{item.token}</span><span className={item.direction === "fake" ? "text-rose-300" : "text-blue-300"}>{item.weight.toFixed(3)}</span></div>)}</div> : <p className="text-sm text-slate-500">No explanation was returned.</p>}<div className="mt-5 flex items-start gap-2 text-xs text-slate-500"><CheckCircle2 size={15} className="mt-0.5 text-emerald-400" /> Explanations describe model behavior, not factual truth.</div><div className="mt-4 flex flex-wrap gap-2 text-[11px] text-slate-500">{Object.entries(result.explainability).map(([name, value]) => <span key={name} className="rounded-full border border-white/10 px-2 py-1">{name}: {value.status}</span>)}</div></div>
          </div>
          <div className="mt-8 border-t border-white/10 pt-6">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div><h3 className="text-sm font-semibold text-slate-200">Evidence verification</h3><p className="mt-1 text-xs text-slate-500">Extract claims first, then review sources one claim at a time.</p></div>
              <div className="flex flex-wrap gap-2"><button onClick={onExtractClaims} disabled={claimsLoading || !articleText.trim()} className="rounded-lg border border-blue-400/30 px-3 py-2 text-xs font-semibold text-blue-200 transition hover:bg-blue-400/10 disabled:opacity-50">{claimsLoading ? "Extracting…" : "Extract verifiable claims"}</button><button onClick={onVerifyEvidence} disabled={verificationLoading || !articleText.trim()} className="rounded-lg bg-emerald-500/15 px-3 py-2 text-xs font-semibold text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-50">{verificationLoading ? "Reviewing…" : "Run evidence review"}</button><button onClick={onRunClaimReport} disabled={verificationLoading || !articleText.trim()} className="rounded-lg bg-violet-500/15 px-3 py-2 text-xs font-semibold text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-50">{verificationLoading ? "Building…" : "Build claim graph"}</button></div>
            </div>
            {claims && <div className="mt-4 rounded-xl border border-white/10 bg-slate-950/50 p-4"><div className="flex flex-wrap items-center justify-between gap-3"><p className="text-xs text-slate-500">Provider: {claims.provider} · {claims.message}</p><span className="rounded-full bg-blue-400/10 px-2 py-1 text-xs text-blue-200">{claims.claims.length} claims</span></div>{claims.claims.length > 0 ? <div className="mt-4 space-y-3">{claims.claims.map((claim) => <div key={claim} className="flex flex-col gap-3 rounded-lg border border-white/10 p-3 sm:flex-row sm:items-center sm:justify-between"><p className="text-sm leading-6 text-slate-300">{claim}</p><button onClick={() => onEvidenceSearch(claim)} disabled={evidenceLoading} className="shrink-0 rounded-lg border border-emerald-400/30 px-3 py-2 text-xs font-semibold text-emerald-200 hover:bg-emerald-400/10 disabled:opacity-50">{evidenceLoading && selectedClaim === claim ? "Searching…" : "Check evidence"}</button></div>)}</div> : <p className="mt-3 text-sm text-slate-500">No independently verifiable claims were found.</p>}</div>}
            {verification && <div className="mt-4 rounded-xl border border-emerald-400/15 bg-emerald-400/[0.04] p-4"><div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-sm font-semibold text-emerald-200">Grounded evidence review</p><p className="mt-1 text-xs text-slate-500">{verification.message}</p></div><span className="rounded-full bg-emerald-400/10 px-2 py-1 text-xs text-emerald-200">{verification.status}</span></div><div className="mt-4 space-y-3">{verification.claims.map((item) => <div key={item.claim} className="rounded-lg border border-white/10 bg-slate-950/40 p-3"><p className="text-sm text-slate-200">{item.claim}</p><p className="mt-2 text-xs uppercase tracking-wide text-amber-200">{item.synthesis.verdict.replaceAll("_", " ")}</p><p className="mt-2 text-sm leading-6 text-slate-400">{item.synthesis.summary}</p></div>)}</div></div>}
            {evidence && <div className="mt-4 rounded-xl border border-white/10 bg-slate-950/50 p-4"><div className="flex flex-wrap gap-2 text-xs"><span className="rounded-full bg-blue-400/10 px-2 py-1 text-blue-200">Status: {evidence.status}</span><span className="rounded-full bg-amber-400/10 px-2 py-1 text-amber-200">Assessment: {evidence.verdict.replaceAll("_", " ")}</span></div><p className="mt-3 text-sm text-slate-400">{evidence.message}</p>{evidence.sources.length > 0 ? <div className="mt-4 space-y-3">{evidence.sources.map((source) => <a key={source.url} href={source.url} target="_blank" rel="noreferrer" className="block rounded-lg border border-white/10 p-3 transition hover:border-blue-300/40"><p className="text-sm font-medium text-blue-200">{source.title || source.rating || "Fact-check review"}</p><p className="mt-1 text-xs text-slate-500">{source.publisher} · {source.publication_date || "Date unavailable"}</p></a>)}</div> : <p className="mt-3 text-xs text-slate-500">No source reviews were returned.</p>}</div>}
          {claimReport && <div className="mt-4 rounded-xl border border-violet-400/20 bg-violet-400/[0.04] p-4"><div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-sm font-semibold text-violet-200">Provenance claim graph</p><p className="mt-1 text-xs text-slate-500">{claimReport.message}</p></div><span className="rounded-full bg-violet-400/10 px-2 py-1 text-xs text-violet-200">{claimReport.overall_assessment.replaceAll("_", " ")}</span></div><p className="mt-3 text-xs text-amber-200">Human review required: {claimReport.human_review_required ? "yes" : "no"} · {claimReport.evidence_graph.nodes.length} nodes · {claimReport.evidence_graph.edges.length} edges</p><div className="mt-4 space-y-3">{claimReport.claims.map((claim) => <div key={claim.claim_id} className="rounded-lg border border-white/10 bg-slate-950/40 p-3"><div className="flex flex-wrap items-center justify-between gap-2"><p className="text-sm text-slate-200">{claim.text}</p><span className="text-[11px] text-slate-500">{claim.claim_id}</span></div><p className="mt-2 text-xs text-slate-400">{claim.verdict.replaceAll("_", " ")} · support {(claim.support_score * 100).toFixed(0)}% · contradiction {(claim.contradiction_score * 100).toFixed(0)}%</p>{claim.evidence.length > 0 ? <div className="mt-3 space-y-2">{claim.evidence.map((source) => <a key={source.source_id} href={source.url} target="_blank" rel="noreferrer" className="block rounded border border-white/10 p-2 hover:border-violet-300/40"><p className="text-xs text-violet-200">#{source.evidence_rank ?? "-"} {source.title || source.rating || "Fact-check review"}</p><p className="mt-1 text-[11px] text-slate-500">{source.publisher || "Publisher unavailable"} · passage {source.passage_available ? "available" : "unavailable"}</p>{source.passage && <p className="mt-1 text-xs leading-5 text-slate-400">{source.passage}</p>}</a>)}</div> : <p className="mt-3 text-xs text-slate-500">No provider evidence was returned.</p>}</div>)}</div></div>}
          </div>
        </section>}
      </div>
    </main>
  );
}
