// Volet latéral d'explicabilité : document, page, scores et extrait exact du chunk indexé.
import { useEffect, useState } from "react";
import { citationReference, normalizeCrossScore } from "../lib/citations";
import type { Citation } from "../types";

interface Props {
  citations: Citation[];
  index: number | null; // null = fermé
  onClose: () => void;
  onSelect: (index: number) => void;
}

export function SourceDrawer({ citations, index, onClose, onSelect }: Props) {
  const [copied, setCopied] = useState(false);
  const open = index !== null && citations[index] !== undefined;
  const citation = open ? citations[index] : undefined;

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  useEffect(() => setCopied(false), [index]);

  const relevance = normalizeCrossScore(citation?.score_cross);

  const copy = async () => {
    if (!citation) return;
    try {
      await navigator.clipboard.writeText(`${citationReference(citation)} ${citation.content || citation.snippet}`);
      setCopied(true);
    } catch {
      setCopied(false); // presse-papiers refusé par le navigateur : rien à faire
    }
  };

  return (
    <>
      <div className={`overlay ${open ? "visible" : ""}`} onClick={onClose} />
      <aside className={`drawer ${open ? "open" : ""}`} aria-hidden={!open}
             aria-label="Extrait source">
        {citation && index !== null && (
          <>
            <header className="drawer-head">
              <div>
                <div className="muted">Source {index + 1} / {citations.length}</div>
                <h3>{citation.source ?? citation.doc_id}</h3>
                <div>Page {citation.page ?? "?"} · {citation.chunk_type === "table"
                  ? "tableau" : "texte"}{citation.lang ? ` · ${citation.lang}` : ""}</div>
              </div>
              <button type="button" className="icon" onClick={onClose} aria-label="Fermer">×</button>
            </header>

            <section className="scores">
              <div>
                <div className="muted">Pertinence (Cross-Encoder)</div>
                <div className="big">{relevance === null ? "n/d"
                  : `${Math.round(relevance * 100)} %`}</div>
                {relevance !== null && (
                  <div className="meter"><span style={{ width: `${relevance * 100}%` }} /></div>
                )}
                <div className="muted small">
                  {`probabilité ${citation.score_cross?.toFixed(4) ?? "n/d"} (sigmoïde)`}
                </div>
              </div>
              <div>
                <div className="muted">Score de fusion RRF</div>
                <div className="big">{citation.score_rrf?.toFixed(4) ?? "n/d"}</div>
                <div className="muted small">dense + BM25, k = 60</div>
              </div>
            </section>

            <section>
              <div className="muted">Extrait indexé dans Qdrant</div>
              <blockquote className="snippet">{citation.content || citation.snippet}</blockquote>
              <div className="muted small">Société : {citation.societe ?? "n/d"} · Exercice :{" "}
                {citation.exercice ?? "n/d"} · Chunk : {citation.chunk_id}</div>
            </section>

            <footer className="drawer-foot">
              <button type="button" onClick={copy}>{copied ? "Référence copiée"
                : "Copier la référence"}</button>
              <div className="nav">
                <button type="button" disabled={index === 0}
                        onClick={() => onSelect(index - 1)}>‹ Précédente</button>
                <button type="button" disabled={index === citations.length - 1}
                        onClick={() => onSelect(index + 1)}>Suivante ›</button>
              </div>
            </footer>
          </>
        )}
      </aside>
    </>
  );
}
