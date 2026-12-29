import { describe, expect, it } from "vitest";
import type { Citation, Telemetry } from "../types";
import {
  averageConfidence,
  confidenceLevel,
  formatMs,
  latencyBars,
  normalizeCrossScore,
  splitCitations,
  tokensPerSecond,
} from "./citations";

function cite(page: number, score_cross: number | null = 0): Citation {
  return {
    chunk_id: `c${page}`, doc_id: "BIAT_2024", source: "BIAT_2024.pdf", page, societe: "biat",
    exercice: 2024, category: null, lang: "fr", chunk_type: "text", score_rrf: 0.03,
    score_cross, snippet: "extrait",
  };
}

describe("splitCitations", () => {
  const sources = [cite(29), cite(30)];

  it("remplace les numéros [n] par des pastilles", () => {
    const parts = splitCitations("Résultat net 812 MD [1] et PNB [2].", sources);
    expect(parts.filter((p) => p.kind === "citation").map((p) => p.kind === "citation" && p.index))
      .toEqual([0, 1]);
  });

  it("reconnaît le format [document, p. N] du prompt système", () => {
    const parts = splitCitations("Loyer 69.000 DT [BIAT_2024.pdf, p. 30].", sources);
    expect(parts).toContainEqual({ kind: "citation", index: 1, label: "2" });
    expect(parts[0]).toEqual({ kind: "text", text: "Loyer 69.000 DT " });
  });

  it("laisse en texte une référence sans source correspondante", () => {
    const parts = splitCitations("Voir [7] et [AUTRE.pdf, p. 3].", sources);
    expect(parts.every((p) => p.kind === "text")).toBe(true);
    expect(parts.map((p) => (p.kind === "text" ? p.text : "")).join("")).toBe(
      "Voir [7] et [AUTRE.pdf, p. 3].");
  });
});

describe("scores et confiance", () => {
  it("garde une probabilité déjà normalisée, convertit un logit brut par sigmoïde", () => {
    expect(normalizeCrossScore(0.9998)).toBe(0.9998); // sortie sigmoïde de sentence-transformers
    expect(normalizeCrossScore(0)).toBe(0);
    expect(normalizeCrossScore(5)!).toBeGreaterThan(0.99);
    expect(normalizeCrossScore(-2)!).toBeCloseTo(0.1192, 3);
    expect(normalizeCrossScore(null)).toBeNull();
  });

  it("moyenne des scores normalisés, en ignorant les valeurs absentes", () => {
    expect(averageConfidence([cite(1, 0.9), cite(2, 0.7), cite(3, null)])).toBeCloseTo(0.8);
    expect(averageConfidence([])).toBeNull();
  });

  it("applique les seuils vert / ambre / rouge de la séance 5", () => {
    expect(confidenceLevel(0.9)).toBe("high");
    expect(confidenceLevel(0.85)).toBe("medium");
    expect(confidenceLevel(0.7)).toBe("medium");
    expect(confidenceLevel(0.69)).toBe("low");
  });
});

describe("télémétrie", () => {
  const t: Telemetry = {
    clientTtftMs: 1000, clientTotalMs: 3000, serverTtftMs: 900, serverTotalMs: 2900,
    retrievalMs: 800, latenciesMs: { encode: 30, dense: 20, sparse: 5, rrf: 1, rerank: 700 },
    tokens: 41, contextTokens: 1200, llmProvider: "ollama",
  };

  it("débit = tokens / temps de génération", () => {
    expect(tokensPerSecond(t)).toBeCloseTo(20.5);
    expect(tokensPerSecond({ ...t, clientTtftMs: null })).toBeNull();
  });

  it("histogramme : étapes du moteur puis génération LLM", () => {
    const bars = latencyBars(t);
    expect(bars.map((b) => b.stage)).toEqual(["encode", "dense", "sparse", "rrf", "rerank", "llm"]);
    expect(bars.at(-1)?.ms).toBe(2000);
  });

  it("formate les durées", () => {
    expect(formatMs(340)).toBe("340 ms");
    expect(formatMs(1500)).toBe("1.5 s");
    expect(formatMs(null)).toBe("n/d");
  });
});
