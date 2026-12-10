import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  FileSearch,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
} from "lucide-react";
import type { Citation, TraceStep } from "../types/api";
import { MarkdownAnswer } from "./MarkdownAnswer";

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  rewrittenQuery?: string;
  isGrounded?: boolean;
  citations: Citation[];
  trace: TraceStep[];
  latencyMs?: number;
  streaming?: boolean;
  error?: string;
}

interface ChatPanelProps {
  messages: ChatMessage[];
  isStreaming: boolean;
  apiKeyConfigured: boolean;
  hasDocuments: boolean;
  selectedDocCount: number;
  onSendQuestion: (question: string) => void;
  onStopStreaming: () => void;
  onInspectCitation: (citation: Citation) => void;
}

const SUGGESTED_QUESTIONS = [
  {
    tag: "Busca Híbrida (Política)",
    text: "Qual é o valor do auxílio home office, o reembolso de internet e o horário core obrigatório?",
  },
  {
    tag: "Arquitetura SRE",
    text: "Como funciona o circuit breaker e para qual Dead-Letter Queue vão eventos com falha?",
  },
  {
    tag: "Anti-Alucinação",
    text: "Qual é o plano de stock options (vesting e cliff) mencionado nos documentos?",
  },
];

export function ChatPanel({
  messages,
  isStreaming,
  apiKeyConfigured,
  hasDocuments,
  selectedDocCount,
  onSendQuestion,
  onStopStreaming,
  onInspectCitation,
}: ChatPanelProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const submitQuestion = () => {
    const trimmed = input.trim();
    if (!trimmed || isStreaming) return;
    setInput("");
    onSendQuestion(trimmed);
  };

  return (
    <section className="chat-main" aria-label="Chat com documentos">
      <div className="chat-messages scroller">
        {!apiKeyConfigured && (
          <div className="banner warning" role="status">
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: "2px" }} />
            <div>
              <strong>Chave Gemini não configurada:</strong> copie{" "}
              <code>.env.example</code> para <code>.env</code>, adicione{" "}
              <code>GOOGLE_API_KEY</code> e reinicie o backend para executar perguntas e
              indexar embeddings.
            </div>
          </div>
        )}

        {messages.length === 0 ? (
          <div className="empty-state">
            <div className="badge accent">
              <Sparkles size={13} />
              <span>LangGraph Agentic RAG · RRF Hybrid Search</span>
            </div>
            <h2>Pergunte aos seus documentos com fontes verificáveis</h2>
            <p>
              Cada pergunta passa por reescrita de consulta, busca híbrida (ChromaDB +
              BM25), validação de contexto contra alucinações e streaming de resposta com
              citações clicáveis.
            </p>
            <div className="prompt-grid">
              {SUGGESTED_QUESTIONS.map((item) => (
                <button
                  key={item.text}
                  type="button"
                  className="prompt-card"
                  disabled={isStreaming}
                  onClick={() => onSendQuestion(item.text)}
                >
                  <span className="prompt-card-tag">{item.tag}</span>
                  <span className="prompt-card-text">{item.text}</span>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) =>
            msg.role === "user" ? (
              <div key={msg.id} className="message-card user">
                <div className="user-bubble">{msg.content}</div>
              </div>
            ) : (
              <div key={msg.id} className="message-card">
                <div className="assistant-bubble">
                  <div className="assistant-meta-row">
                    <div className="trace-strip">
                      {msg.trace.map((step, idx) => (
                        <span
                          key={`${step.step}-${idx}`}
                          className="trace-pill"
                          title={step.detail}
                        >
                          {step.label}
                        </span>
                      ))}
                    </div>

                    {!msg.streaming && msg.isGrounded !== undefined && (
                      <span
                        className={`badge ${msg.isGrounded ? "success" : "warning"}`}
                      >
                        {msg.isGrounded ? (
                          <>
                            <CheckCircle2 size={13} />
                            <span>Fundamentado nos docs</span>
                          </>
                        ) : (
                          <>
                            <ShieldAlert size={13} />
                            <span>Evidência insuficiente</span>
                          </>
                        )}
                      </span>
                    )}
                  </div>

                  {msg.rewrittenQuery && (
                    <div className="rewritten-query">
                      Query otimizada: {msg.rewrittenQuery}
                    </div>
                  )}

                  {msg.error ? (
                    <div className="banner danger" role="alert">
                      <span>{msg.error}</span>
                    </div>
                  ) : (
                    <div className="answer-body">
                      {msg.content ? (
                        <MarkdownAnswer
                          content={msg.content}
                          citations={msg.citations}
                          onInspectCitation={onInspectCitation}
                        />
                      ) : msg.streaming ? (
                        "Processando pipeline RAG..."
                      ) : (
                        ""
                      )}
                    </div>
                  )}

                  {msg.citations.length > 0 && (
                    <div className="citations-strip">
                      {msg.citations.map((cite) => (
                        <button
                          key={cite.chunk_id}
                          type="button"
                          className="citation-card-btn"
                          onClick={() => onInspectCitation(cite)}
                        >
                          <FileSearch size={14} />
                          <span>
                            <strong>[{cite.index}]</strong> {cite.filename} · pág.{" "}
                            {cite.page}
                          </span>
                          <span className="badge">
                            RRF {cite.rrf_score.toFixed(3)}
                          </span>
                        </button>
                      ))}
                    </div>
                  )}

                  {msg.latencyMs !== undefined && !msg.streaming && (
                    <div
                      style={{
                        fontSize: "0.74rem",
                        color: "var(--text-muted)",
                        textAlign: "right",
                      }}
                    >
                      Latência total: {(msg.latencyMs / 1000).toFixed(2)}s
                    </div>
                  )}
                </div>
              </div>
            )
          )
        )}
        <div ref={endRef} />
      </div>

      <div className="composer-wrap">
        <form
          className="composer-form"
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion();
          }}
        >
          <div className="composer-box">
            <textarea
              className="composer-textarea"
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitQuestion();
                }
              }}
              placeholder={
                hasDocuments
                  ? "Faça uma pergunta sobre os documentos indexados..."
                  : "Carregue os exemplos ou envie um PDF/MD na barra lateral e pergunte..."
              }
              aria-label="Pergunta sobre os documentos"
            />
            {isStreaming ? (
              <button
                type="button"
                className="btn btn-danger"
                onClick={onStopStreaming}
              >
                <Square size={15} />
                <span>Parar</span>
              </button>
            ) : (
              <button
                type="submit"
                className="btn btn-primary"
                disabled={!input.trim()}
              >
                <Send size={15} />
                <span>Enviar</span>
              </button>
            )}
          </div>
          <div className="composer-footer">
            <span>
              {selectedDocCount > 0
                ? `Escopo filtrado: ${selectedDocCount} documento(s) selecionado(s)`
                : "Escopo: todos os documentos indexados"}
            </span>
            <span>Enter envia · Shift+Enter quebra linha</span>
          </div>
        </form>
      </div>
    </section>
  );
}
