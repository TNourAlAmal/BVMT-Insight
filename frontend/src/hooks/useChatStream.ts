// Custom Hook de streaming : toute la logique réseau SSE est ici, les composants ne font
// qu'afficher. POST /api/v1/chat/stream via fetch-event-source (EventSource ne fait que du GET).
import { useCallback, useEffect, useRef, useState } from "react";
import { EventStreamContentType, fetchEventSource } from "@microsoft/fetch-event-source";
import type { ChatMessage, Filters, StreamEvent, Telemetry } from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
const STREAM_URL = `${API_BASE.replace(/\/$/, "")}/api/v1/chat/stream`;

class FatalStreamError extends Error {}

function newId(): string {
  return crypto.randomUUID();
}

function emptyTelemetry(): Telemetry {
  return {
    clientTtftMs: null, clientTotalMs: null, serverTtftMs: null, serverTotalMs: null,
    retrievalMs: null, latenciesMs: {}, tokens: 0, contextTokens: null, llmProvider: null,
  };
}

/** Message d'erreur lisible à partir d'une réponse HTTP non SSE (422, 500...). */
async function describeHttpError(response: Response): Promise<string> {
  const requestId = response.headers.get("X-Request-ID");
  let detail = `HTTP ${response.status}`;
  try {
    const body = (await response.json()) as { error?: { message?: string } };
    if (body.error?.message) detail = `${detail} : ${body.error.message}`;
  } catch {
    /* corps non JSON : on garde le code HTTP */
  }
  return requestId ? `${detail} (requête ${requestId})` : detail;
}

export interface UseChatStream {
  messages: ChatMessage[];
  isStreaming: boolean;
  send: (prompt: string, filters?: Filters) => Promise<void>;
  stop: () => void;
  reset: () => void;
}

export function useChatStream(): UseChatStream {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const sessionId = useRef<string>(newId());
  const abortRef = useRef<AbortController | null>(null);
  // Buffer de tokens : accumulé dans une ref et affiché au plus une fois par image
  // (requestAnimationFrame) au lieu d'un setState par token.
  const bufferRef = useRef("");
  const frameRef = useRef<number | null>(null);

  const patchAssistant = useCallback((id: string, patch: (m: ChatMessage) => ChatMessage) => {
    setMessages((all) => all.map((m) => (m.id === id ? patch(m) : m)));
  }, []);

  const flush = useCallback((id: string) => {
    frameRef.current = null;
    const chunk = bufferRef.current;
    if (!chunk) return;
    bufferRef.current = "";
    patchAssistant(id, (m) => ({ ...m, content: m.content + chunk }));
  }, [patchAssistant]);

  const scheduleFlush = useCallback((id: string) => {
    if (frameRef.current === null) {
      frameRef.current = requestAnimationFrame(() => flush(id));
    }
  }, [flush]);

  const finish = useCallback((id: string, status: ChatMessage["status"], error?: string) => {
    if (frameRef.current !== null) cancelAnimationFrame(frameRef.current);
    flush(id); // les derniers tokens du buffer ne doivent pas être perdus
    patchAssistant(id, (m) => ({ ...m, status, stage: undefined, ...(error ? { error } : {}) }));
    abortRef.current = null;
    setIsStreaming(false);
  }, [flush, patchAssistant]);

  const stop = useCallback(() => {
    // Coupe la connexion HTTP : le serveur détecte la déconnexion, arrête le LLM et enregistre
    // la réponse partielle avec status = cancelled.
    abortRef.current?.abort();
  }, []);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    sessionId.current = newId();
    setMessages([]);
  }, []);

  useEffect(() => () => abortRef.current?.abort(), []); // démontage : pas de flux orphelin

  const send = useCallback(async (prompt: string, filters?: Filters) => {
    const text = prompt.trim();
    if (text.length < 3 || abortRef.current) return;
    const assistantId = newId();
    const controller = new AbortController();
    abortRef.current = controller;
    bufferRef.current = "";
    setIsStreaming(true);
    setMessages((all) => [
      ...all,
      { id: newId(), role: "user", content: text, status: "done", citations: [] },
      { id: assistantId, role: "assistant", content: "", status: "streaming",
        stage: "Connexion...", citations: [], telemetry: emptyTelemetry() },
    ]);

    const started = performance.now();
    const elapsed = () => Math.round(performance.now() - started);
    const setTelemetry = (patch: Partial<Telemetry>) =>
      patchAssistant(assistantId, (m) => ({
        ...m, telemetry: { ...(m.telemetry ?? emptyTelemetry()), ...patch },
      }));
    let firstToken = true;
    let tokens = 0;
    let finished = false;

    const handle = (event: StreamEvent) => {
      switch (event.type) {
        case "status":
          patchAssistant(assistantId, (m) => ({ ...m, stage: event.message }));
          break;
        case "sources":
          patchAssistant(assistantId, (m) => ({ ...m, citations: event.sources }));
          setTelemetry({ retrievalMs: event.retrieval_ms, latenciesMs: event.latencies_ms,
                         contextTokens: event.context_tokens });
          break;
        case "token":
          tokens += 1;
          if (firstToken) {
            firstToken = false;
            setTelemetry({ clientTtftMs: elapsed() });
            patchAssistant(assistantId, (m) => ({ ...m, stage: undefined }));
          }
          bufferRef.current += event.content;
          scheduleFlush(assistantId);
          break;
        case "done":
          finished = true;
          setTelemetry({ clientTotalMs: elapsed(), serverTtftMs: event.ttft_ms,
                         serverTotalMs: event.total_latency_ms, retrievalMs: event.retrieval_ms,
                         tokens, llmProvider: event.llm_provider });
          finish(assistantId, "done");
          break;
        case "error":
          finished = true;
          finish(assistantId, "error", event.message);
          break;
      }
    };

    try {
      await fetchEventSource(STREAM_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: text, session_id: sessionId.current,
                               ...(filters && Object.keys(filters).length ? { filters } : {}) }),
        signal: controller.signal,
        openWhenHidden: true, // sinon la requête POST serait rejouée au retour sur l'onglet
        async onopen(response) {
          const type = response.headers.get("content-type") ?? "";
          if (response.ok && type.startsWith(EventStreamContentType)) return;
          throw new FatalStreamError(await describeHttpError(response));
        },
        onmessage(message) {
          if (!message.data) return; // commentaires « : ping » de keep-alive
          handle(JSON.parse(message.data) as StreamEvent);
        },
        onclose() {
          if (!finished) throw new FatalStreamError("Connexion fermée par le serveur avant la fin.");
        },
        onerror(err) {
          throw err; // pas de reconnexion automatique : on ne relance pas une question
        },
      });
      // fetchEventSource se résout (sans erreur) quand le signal est annulé : bouton Stop
      if (controller.signal.aborted && !finished) {
        setTelemetry({ clientTotalMs: elapsed(), tokens });
        finish(assistantId, "stopped");
      }
    } catch (err) {
      if (controller.signal.aborted) {
        setTelemetry({ clientTotalMs: elapsed(), tokens });
        finish(assistantId, "stopped");
      } else if (!finished) {
        const message = err instanceof Error ? err.message : String(err);
        finish(assistantId, "error",
               message === "Failed to fetch" ? `API injoignable (${API_BASE}).` : message);
      }
    }
  }, [finish, patchAssistant, scheduleFlush]);

  return { messages, isStreaming, send, stop, reset };
}
