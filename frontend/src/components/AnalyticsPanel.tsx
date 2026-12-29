// Bandeau télémétrique sous chaque réponse : TTFT, latence totale, débit, jauge de confiance
// et histogramme de latence par étape (dense, BM25, Cross-Encoder, LLM).
import {
  averageConfidence,
  confidenceLevel,
  formatMs,
  latencyBars,
  tokensPerSecond,
} from "../lib/citations";
import type { Citation, Telemetry } from "../types";

interface Props {
  telemetry: Telemetry;
  citations: Citation[];
}

const LEVEL_TEXT = { high: "élevée", medium: "moyenne", low: "faible" } as const;

export function AnalyticsPanel({ telemetry, citations }: Props) {
  const confidence = averageConfidence(citations);
  const level = confidence === null ? null : confidenceLevel(confidence);
  const speed = tokensPerSecond(telemetry);
  const bars = latencyBars(telemetry);
  const maxMs = Math.max(1, ...bars.map((b) => b.ms));

  return (
    <div className="analytics">
      <div className="kpis">
        <div className="kpi"><span>TTFT</span><b>{formatMs(telemetry.clientTtftMs)}</b></div>
        <div className="kpi"><span>Latence totale</span>
          <b>{formatMs(telemetry.clientTotalMs)}</b></div>
        <div className="kpi"><span>Débit</span>
          <b>{speed === null ? "n/d" : `${speed.toFixed(1)} tok/s`}</b></div>
        <div className={`kpi gauge ${level ?? ""}`}>
          <span>Confiance moyenne</span>
          <b>{confidence === null ? "n/d" : `${Math.round(confidence * 100)} %`}</b>
          {confidence !== null && (
            <div className="meter"><span style={{ width: `${confidence * 100}%` }} /></div>
          )}
        </div>
      </div>
      {level === "low" && (
        <div className="warn">Confiance documentaire faible : vérifiez les sources avant
          d'utiliser cette réponse.</div>
      )}
      {bars.length > 0 && (
        <div className="bars" aria-label="Latence par étape">
          {bars.map((b) => (
            <div key={b.stage} className="bar-row">
              <span className="bar-label">{b.label}</span>
              <span className="bar-track">
                <span className={`bar ${b.stage}`} style={{ width: `${(b.ms / maxMs) * 100}%` }} />
              </span>
              <span className="bar-value">{formatMs(b.ms)}</span>
            </div>
          ))}
        </div>
      )}
      <div className="muted small">
        Serveur : TTFT {formatMs(telemetry.serverTtftMs)}, total {formatMs(telemetry.serverTotalMs)},
        retrieval {formatMs(telemetry.retrievalMs)} · {telemetry.tokens} fragments ·
        LLM {telemetry.llmProvider ?? "n/d"}
        {level ? ` · confiance ${LEVEL_TEXT[level]}` : ""}
      </div>
    </div>
  );
}
