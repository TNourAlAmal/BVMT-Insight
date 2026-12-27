// Zone de saisie : question, filtres de métadonnées, bouton Envoyer / Stop.
import { useState, type FormEvent, type KeyboardEvent } from "react";
import type { Filters } from "../types";

interface Props {
  isStreaming: boolean;
  onSend: (prompt: string, filters?: Filters) => void;
  onStop: () => void;
}

export function PromptInput({ isStreaming, onSend, onStop }: Props) {
  const [prompt, setPrompt] = useState("");
  const [societe, setSociete] = useState("");
  const [exercice, setExercice] = useState("");

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    if (isStreaming || prompt.trim().length < 3) return;
    const filters: Filters = {};
    if (societe.trim()) filters.societe = societe.trim().toLowerCase();
    const year = Number(exercice);
    if (exercice && Number.isInteger(year)) filters.exercice = year;
    onSend(prompt, filters);
    setPrompt("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key !== "Enter" || e.shiftKey || e.nativeEvent.isComposing) return; // Maj+Entrée : ligne
    e.preventDefault(); // sinon un retour à la ligne reste dans le champ vidé
    submit();
  };

  return (
    <form className="prompt" onSubmit={submit}>
      <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} onKeyDown={onKeyDown}
                placeholder="Votre question (3 à 2000 caractères)…" maxLength={2000} rows={2}
                aria-label="Question" />
      <div className="prompt-row">
        <input value={societe} onChange={(e) => setSociete(e.target.value)}
               placeholder="Société (ex. biat)" aria-label="Filtre société" />
        <input value={exercice} onChange={(e) => setExercice(e.target.value)}
               placeholder="Exercice (ex. 2024)" inputMode="numeric" aria-label="Filtre exercice" />
        {isStreaming ? (
          <button type="button" className="stop" onClick={onStop}>■ Stop</button>
        ) : (
          <button type="submit" disabled={prompt.trim().length < 3}>Envoyer</button>
        )}
      </div>
    </form>
  );
}
