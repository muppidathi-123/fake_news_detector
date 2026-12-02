"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { AlertCircle, ArrowRight, CheckCircle2, Info, Loader2, ShieldCheck } from "lucide-react";
import { useState } from "react";
import { useForm } from "react-hook-form";
import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { z } from "zod";

import { analyzeArticle, PredictionResult } from "@/lib/api";

const formSchema = z.object({
  headline: z.string().max(500, "Headline must be 500 characters or less").optional(),
  text: z.string().trim().min(20, "Article text must contain at least 20 characters").max(20_000),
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
  const { register, handleSubmit, setValue, formState: { errors } } = useForm<FormValues>({
    resolver: zodResolver(formSchema),
    defaultValues: { headline: "", text: "" },
  });

  const onSubmit = async (values: FormValues) => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await analyzeArticle(values));
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "Unable to reach the API.");
    } finally {
      setLoading(false);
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
              <p className="mt-2 text-sm leading-6 text-amber-100/60">Source retrieval is a separate workflow and is not configured in this MVP. Always inspect original sources for important claims.</p>
            </div>
          </aside>
        </section>

        {result && <section className="mt-10 rounded-2xl border border-white/10 bg-white/[0.04] p-5 sm:p-7">
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4"><div><p className="text-xs uppercase tracking-[0.2em] text-blue-300">Analysis result</p><h2 className="mt-2 text-2xl font-semibold text-white">{result.label.replaceAll("_", " ")}</h2></div><p className="text-sm text-slate-400">{(result.confidence * 100).toFixed(1)}% model confidence</p></div>
          <div className="grid gap-8 lg:grid-cols-[220px_1fr]">
            <div className="h-52"><ResponsiveContainer width="100%" height="100%"><PieChart><Pie data={probabilityData} dataKey="value" nameKey="name" innerRadius={55} outerRadius={80} paddingAngle={4}>{probabilityData.map((entry, index) => <Cell key={entry.name} fill={colors[index]} />)}</Pie><Tooltip formatter={(value) => `${(Number(value) * 100).toFixed(1)}%`} /></PieChart></ResponsiveContainer></div>
            <div><h3 className="mb-3 text-sm font-semibold text-slate-200">Influential patterns</h3>{result.explanation.length ? <div className="grid gap-2 sm:grid-cols-2">{result.explanation.slice(0, 10).map((item) => <div key={`${item.token}-${item.weight}`} className="flex items-center justify-between rounded-lg bg-slate-950/60 px-3 py-2 text-sm"><span className="text-slate-300">{item.token}</span><span className={item.direction === "fake" ? "text-rose-300" : "text-blue-300"}>{item.weight.toFixed(3)}</span></div>)}</div> : <p className="text-sm text-slate-500">No explanation was returned.</p>}<div className="mt-5 flex items-start gap-2 text-xs text-slate-500"><CheckCircle2 size={15} className="mt-0.5 text-emerald-400" /> Explanations describe model behavior, not factual truth.</div><div className="mt-4 flex flex-wrap gap-2 text-[11px] text-slate-500">{Object.entries(result.explainability).map(([name, value]) => <span key={name} className="rounded-full border border-white/10 px-2 py-1">{name}: {value.status}</span>)}</div></div>
          </div>
        </section>}
      </div>
    </main>
  );
}
