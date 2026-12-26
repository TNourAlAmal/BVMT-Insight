import { useCallback, useState } from "react";
import { ChatWindow } from "./components/ChatWindow";
import { PromptInput } from "./components/PromptInput";
import { SourceDrawer } from "./components/SourceDrawer";
import { useChatStream } from "./hooks/useChatStream";
import type { Citation } from "./types";

export function App() {
  const { messages, isStreaming, send, stop, reset } = useChatStream();
  const [drawer, setDrawer] = useState<{ citations: Citation[]; index: number | null }>(
    { citations: [], index: null },
  );

  const openCitation = useCallback((citations: Citation[], index: number) => {
    setDrawer({ citations, index });
  }, []);
  const closeDrawer = useCallback(() => setDrawer((d) => ({ ...d, index: null })), []);

  return (
    <div className="app">
      <header className="topbar">
        <div>
          <h1>BVMT-Insight</h1>
          <span className="muted">Assistant RAG sur les rapports annuels de la Bourse de Tunis
          </span>
        </div>
        <button type="button" onClick={reset} disabled={messages.length === 0}>
          Nouvelle conversation
        </button>
      </header>
      <main className="chat">
        <ChatWindow messages={messages} onOpenCitation={openCitation} />
      </main>
      <PromptInput isStreaming={isStreaming} onSend={(p, f) => void send(p, f)} onStop={stop} />
      <SourceDrawer citations={drawer.citations} index={drawer.index} onClose={closeDrawer}
                    onSelect={(index) => setDrawer((d) => ({ ...d, index }))} />
    </div>
  );
}
