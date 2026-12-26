// Fonctions pures (testées par Vitest) : pastilles de citation, normalisation des scores,
// jauge de confiance et statistiques de latence.
import type { Citation, Telemetry } from "../types";

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "citation"; index: number; label: string }; // index dans la liste des sources

// Deux formats de référence possibles dans la réponse du LLM :
//   [2]                         numéro d'extrait (ordre des sources)
//   [BIAT_2024.pdf, p. 29]      document et page (format imposé par le prompt système)
const CITATION_RE = /\[(\d{1,2})\]|\[([^\[\],]+?),\s*p\.\s*(\d+)\]/g;

function findByDocPage(citations: Citation[], doc: string, page: number): number {
  const wanted = doc.trim().toLowerCase().replace(/\.pdf$/, "");
  return citations.findIndex((c) => {
    const names = [c.source, c.doc_id]
      .filter((n): n is string => Boolean(n))
      .map((n) => n.toLowerCase().replace(/\.pdf$/, ""));
    return c.page === page && names.includes(wanted);
  });
}

/** Découpe le texte en segments ; une référence sans source correspondante reste du texte. */
export function splitCitations(text: string, citations: Citation[]): Segment[] {
  const segments: Segment[] = [];
  let last = 0;
  for (const match of text.matchAll(CITATION_RE)) {
    const at = match.index ?? 0;
    let index = -1;
    if (match[1] !== undefined) {
      const n = Number(match[1]);
      index = n >= 1 && n <= citations.length ? n - 1 : -1;
    } else if (match[2] !== undefined && match[3] !== undefined) {
      index = findByDocPage(citations, match[2], Number(match[3]));
    }
    if (index < 0) continue;
    if (at > last) segments.push({ kind: "text", text: text.slice(last, at) });
    segments.push({ kind: "citation", index, label: String(index + 1) });
    last = at + match[0].length;
  }
  if (last < text.length) segments.push({ kind: "text", text: text.slice(last) });
  return segments;
}

/** Score du Cross-Encoder -> pertinence dans [0, 1].
 * sentence-transformers applique déjà une sigmoïde aux modèles bge-reranker (1 sortie) : un score
 * dans [0, 1] est gardé tel quel. Un logit brut (hors de [0, 1]) est converti par sigmoïde. */
export function normalizeCrossScore(score: number | null | undefined): number | null {
  if (score === null || score === undefined || Number.isNaN(score)) return null;
  if (score >= 0 && score <= 1) return score;
  return 1 / (1 + Math.exp(-score));
}

/** Confiance moyenne des extraits retenus (scores Cross-Encoder normalisés). */
export function averageConfidence(citations: Citation[]): number | null {
  const values = citations
    .map((c) => normalizeCrossScore(c.score_cross))
    .filter((v): v is number => v !== null);
  if (values.length === 0) return null;
  return values.reduce((a, b) => a + b, 0) / values.length;
}

export type ConfidenceLevel = "high" | "medium" | "low";

/** Seuils de la séance 5 : vert > 0,85 ; ambre 0,70 à 0,85 ; rouge < 0,70. */
export function confidenceLevel(value: number): ConfidenceLevel {
  if (value > 0.85) return "high";
  if (value >= 0.7) return "medium";
  return "low";
}

/** Débit en fragments par seconde, mesuré entre le 1er et le dernier token. */
export function tokensPerSecond(t: Telemetry): number | null {
  if (t.clientTtftMs === null || t.clientTotalMs === null || t.tokens < 2) return null;
  const seconds = (t.clientTotalMs - t.clientTtftMs) / 1000;
  return seconds > 0 ? t.tokens / seconds : null;
}

export interface StageBar {
  stage: string;
  label: string;
  ms: number;
}

const STAGE_LABELS: Record<string, string> = {
  encode: "Encodage requête",
  dense: "Qdrant dense",
  sparse: "BM25",
  rrf: "Fusion RRF",
  rerank: "Cross-Encoder",
  llm: "LLM (génération)",
};

/** Barres de l'histogramme de latence par étape ; la génération = total serveur - TTFT. */
export function latencyBars(t: Telemetry): StageBar[] {
  const bars: StageBar[] = ["encode", "dense", "sparse", "rrf", "rerank"]
    .filter((s) => t.latenciesMs[s] !== undefined)
    .map((s) => ({ stage: s, label: STAGE_LABELS[s] ?? s, ms: t.latenciesMs[s] ?? 0 }));
  if (t.serverTotalMs !== null && t.serverTtftMs !== null) {
    bars.push({ stage: "llm", label: STAGE_LABELS.llm ?? "llm",
                ms: Math.max(0, t.serverTotalMs - t.serverTtftMs) });
  }
  return bars;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms === null || ms === undefined) return "n/d";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

export function citationReference(c: Citation): string {
  return `[${c.source ?? c.doc_id ?? "document"}, p. ${c.page ?? "?"}]`;
}
