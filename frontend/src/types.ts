// Types des événements SSE émis par l'API (miroir des DTOs Pydantic de app/schemas/chat.py).

export interface Citation {
  chunk_id: string;
  doc_id: string | null;
  source: string | null;
  page: number | null;
  societe: string | null;
  exercice: number | null;
  category: string | null;
  lang: string | null;
  chunk_type: string | null;
  score_rrf: number | null;
  score_cross: number | null;
  snippet: string; // début du chunk (300 caractères)
  content?: string; // texte exact ; absent des anciens messages enregistrés
}

export interface StatusEvent {
  type: "status";
  stage: "retrieval" | "generation";
  message: string;
}

export interface SourcesEvent {
  type: "sources";
  sources: Citation[];
  retrieval_ms: number;
  latencies_ms: Record<string, number>;
  context_tokens: number;
}

export interface TokenEvent {
  type: "token";
  content: string;
}

export interface DoneEvent {
  type: "done";
  session_id: string;
  message_id: string | null;
  sources: Citation[];
  latency_ms: number;
  total_latency_ms: number;
  ttft_ms: number | null;
  retrieval_ms: number;
  llm_provider: string;
}

export interface ErrorEvent {
  type: "error";
  code: string;
  message: string;
}

export type StreamEvent = StatusEvent | SourcesEvent | TokenEvent | DoneEvent | ErrorEvent;

export interface Filters {
  societe?: string;
  exercice?: number;
}

export type MessageStatus = "streaming" | "done" | "stopped" | "error";

// Mesures d'une réponse : côté client (navigateur) et côté serveur (événement done).
export interface Telemetry {
  clientTtftMs: number | null; // soumission -> 1er token affiché
  clientTotalMs: number | null; // soumission -> fin du flux
  serverTtftMs: number | null;
  serverTotalMs: number | null;
  retrievalMs: number | null;
  latenciesMs: Record<string, number>; // encode, dense, sparse, rrf, rerank
  tokens: number; // fragments reçus
  contextTokens: number | null;
  llmProvider: string | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  status: MessageStatus;
  stage?: string; // message d'attente : « Recherche... », « Génération... »
  citations: Citation[];
  telemetry?: Telemetry;
  error?: string;
}
