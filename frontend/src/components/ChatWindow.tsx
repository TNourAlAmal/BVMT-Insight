// Historique de la conversation : bulles, curseur clignotant pendant la frappe, pastilles de
// citation cliquables. Composant de présentation pur : aucune logique réseau.
import { memo, useEffect, useRef } from "react";
import { splitCitations } from "../lib/citations";
import type { ChatMessage, Citation } from "../types";
import { AnalyticsPanel } from "./AnalyticsPanel";

interface Props {
  messages: ChatMessage[];
  onOpenCitation: (citations: Citation[], index: number) => void;
}

const AssistantText = memo(function AssistantText({ message, onOpenCitation }: {
  message: ChatMessage;
  onOpenCitation: Props["onOpenCitation"];
}) {
  const segments = splitCitations(message.content, message.citations);
  return (
    <p className="text">
      {segments.map((s, i) =>
        s.kind === "text" ? (
          <span key={i}>{s.text}</span>
        ) : (
          <button key={i} type="button" className="badge"
                  title="Voir l'extrait source"
                  onClick={() => onOpenCitation(message.citations, s.index)}>
            {s.label}
          </button>
        ),
      )}
      {message.status === "streaming" && <span className="cursor" aria-hidden="true" />}
    </p>
  );
});

function SourceBar({ message, onOpenCitation }: {
  message: ChatMessage;
  onOpenCitation: Props["onOpenCitation"];
}) {
  if (message.citations.length === 0) return null;
  return (
    <div className="source-bar">
      <span className="muted">Sources :</span>
      {message.citations.map((c, i) => (
        <button key={c.chunk_id} type="button" className="source-chip"
                onClick={() => onOpenCitation(message.citations, i)}>
          <span className="badge static">{i + 1}</span>
          {c.source ?? c.doc_id} · p. {c.page ?? "?"}
        </button>
      ))}
    </div>
  );
}

export function ChatWindow({ messages, onOpenCitation }: Props) {
  const endRef = useRef<HTMLDivElement>(null);
  const last = messages[messages.length - 1];
  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages.length, last?.content.length]);

  if (messages.length === 0) {
    return (
      <div className="empty">
        <h2>Posez une question sur les rapports annuels</h2>
        <p className="muted">Exemples : « Quel est le résultat net de l'exercice 2024 ? »,
          « Quel est le loyer mensuel de l'agence HEXAGONE ? »</p>
      </div>
    );
  }

  return (
    <div className="messages" aria-live="polite">
      {messages.map((m) =>
        m.role === "user" ? (
          <div key={m.id} className="bubble user">{m.content}</div>
        ) : (
          <div key={m.id} className="bubble assistant">
            {m.stage && <div className="stage"><span className="spinner" />{m.stage}</div>}
            <AssistantText message={m} onOpenCitation={onOpenCitation} />
            {m.status === "stopped" && <div className="note">Génération interrompue.</div>}
            {m.status === "error" && <div className="error-banner">{m.error}</div>}
            <SourceBar message={m} onOpenCitation={onOpenCitation} />
            {m.telemetry && m.status !== "streaming" && (
              <AnalyticsPanel telemetry={m.telemetry} citations={m.citations} />
            )}
          </div>
        ),
      )}
      <div ref={endRef} />
    </div>
  );
}
