import { useCallback, useEffect, useRef, useState } from "react";
import { ChatPanel, type ChatMessage } from "./components/ChatPanel";
import { CitationDialog } from "./components/CitationDialog";
import { DocumentSidebar } from "./components/DocumentSidebar";
import { EvaluationPanel } from "./components/EvaluationPanel";
import { Header, type ActiveTab } from "./components/Header";
import {
  deleteDocument,
  fetchDocuments,
  fetchHealth,
  fetchLatestEvaluation,
  loadSampleDocuments,
  runEvaluationSuite,
  streamQuestion,
  uploadDocument,
} from "./services/api";
import type {
  Citation,
  DocumentInfo,
  EvalReport,
  HealthResponse,
  StreamEvent,
} from "./types/api";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("chat");
  const [mobileDocsOpen, setMobileDocsOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [isLoadingSamples, setIsLoadingSamples] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [inspectedCitation, setInspectedCitation] = useState<Citation | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [isRunningEval, setIsRunningEval] = useState(false);
  const [evalError, setEvalError] = useState<string | null>(null);

  const refreshAll = useCallback(async () => {
    try {
      const [h, docs] = await Promise.all([fetchHealth(), fetchDocuments()]);
      setHealth(h);
      setHealthError(null);
      setDocuments(docs);
      setSelectedDocIds((prev) =>
        prev.filter((id) => docs.some((doc) => doc.doc_id === id))
      );
    } catch (err) {
      setHealthError(
        err instanceof Error ? err.message : "Não foi possível conectar à API."
      );
    }

    try {
      const latest = await fetchLatestEvaluation();
      setEvalReport(latest);
    } catch {
      // Ignore if backend is offline initially
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleUploadFiles = async (files: FileList | File[]) => {
    setUploadError(null);
    setIsUploading(true);
    try {
      for (const file of Array.from(files)) {
        await uploadDocument(file);
      }
      await refreshAll();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Falha ao indexar arquivo.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleLoadSamples = async () => {
    setUploadError(null);
    setIsLoadingSamples(true);
    try {
      await loadSampleDocuments();
      await refreshAll();
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Falha ao carregar exemplos."
      );
    } finally {
      setIsLoadingSamples(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    setUploadError(null);
    try {
      await deleteDocument(docId);
      await refreshAll();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Falha ao remover documento.");
    }
  };

  const handleToggleDocFilter = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  };

  const handleSendQuestion = async (question: string) => {
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: question,
      citations: [],
      trace: [],
    };
    const assistantId = `assistant-${Date.now()}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      citations: [],
      trace: [],
      streaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const updateAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
      setMessages((prev) =>
        prev.map((m) => (m.id === assistantId ? updater(m) : m))
      );
    };

    try {
      await streamQuestion(
        question,
        selectedDocIds,
        (event: StreamEvent) => {
          if (event.type === "step") {
            updateAssistant((m) => ({
              ...m,
              trace: [
                ...m.trace,
                { step: event.step, label: event.label, detail: event.detail },
              ],
            }));
          } else if (event.type === "citations") {
            updateAssistant((m) => ({ ...m, citations: event.citations }));
          } else if (event.type === "token") {
            updateAssistant((m) => ({ ...m, content: m.content + event.text }));
          } else if (event.type === "done") {
            updateAssistant((m) => ({
              ...m,
              isGrounded: event.is_grounded,
              rewrittenQuery: event.rewritten_query,
              latencyMs: event.latency_ms,
              trace: event.trace.length > 0 ? event.trace : m.trace,
              streaming: false,
            }));
          } else if (event.type === "error") {
            updateAssistant((m) => ({
              ...m,
              error: event.message,
              streaming: false,
            }));
          }
        },
        controller.signal
      );
      updateAssistant((m) => ({ ...m, streaming: false }));
    } catch (err) {
      if ((err as Error).name === "AbortError") {
        updateAssistant((m) => ({
          ...m,
          content: m.content || "Geração interrompida pelo usuário.",
          streaming: false,
        }));
      } else {
        updateAssistant((m) => ({
          ...m,
          error:
            err instanceof Error
              ? err.message
              : "Erro ao processar a consulta RAG.",
          streaming: false,
        }));
      }
    } finally {
      abortRef.current = null;
      setIsStreaming(false);
    }
  };

  const handleStopStreaming = () => {
    abortRef.current?.abort();
  };

  const handleRunEvaluation = async () => {
    setEvalError(null);
    setIsRunningEval(true);
    try {
      const report = await runEvaluationSuite();
      setEvalReport(report);
    } catch (err) {
      setEvalError(
        err instanceof Error ? err.message : "Erro ao executar avaliação."
      );
    } finally {
      setIsRunningEval(false);
    }
  };

  return (
    <div className="app-shell">
      <Header
        activeTab={activeTab}
        onChangeTab={setActiveTab}
        health={health}
        healthError={healthError}
        mobileDocsOpen={mobileDocsOpen}
        onToggleMobileDocs={() => setMobileDocsOpen((prev) => !prev)}
      />

      {activeTab === "chat" ? (
        <main className="workspace">
          <DocumentSidebar
            documents={documents}
            selectedDocIds={selectedDocIds}
            onToggleDocFilter={handleToggleDocFilter}
            onClearFilter={() => setSelectedDocIds([])}
            onUploadFiles={handleUploadFiles}
            onLoadSamples={handleLoadSamples}
            onDeleteDocument={handleDeleteDocument}
            isUploading={isUploading}
            isLoadingSamples={isLoadingSamples}
            uploadError={uploadError}
            collapsedMobile={!mobileDocsOpen}
          />
          <ChatPanel
            messages={messages}
            isStreaming={isStreaming}
            apiKeyConfigured={health?.api_key_configured ?? true}
            hasDocuments={documents.length > 0}
            selectedDocCount={selectedDocIds.length}
            onSendQuestion={(q) => void handleSendQuestion(q)}
            onStopStreaming={handleStopStreaming}
            onInspectCitation={setInspectedCitation}
          />
        </main>
      ) : (
        <EvaluationPanel
          report={evalReport}
          isRunning={isRunningEval}
          error={evalError}
          apiKeyConfigured={health?.api_key_configured ?? true}
          hasDocuments={documents.length > 0}
          onRunEvaluation={handleRunEvaluation}
        />
      )}

      <CitationDialog
        citation={inspectedCitation}
        onClose={() => setInspectedCitation(null)}
      />
    </div>
  );
}

export default App;
