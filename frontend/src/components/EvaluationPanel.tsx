import { Play, RefreshCw } from "lucide-react";
import type { EvalReport } from "../types/api";

interface EvaluationPanelProps {
  report: EvalReport | null;
  isRunning: boolean;
  error: string | null;
  apiKeyConfigured: boolean;
  hasDocuments: boolean;
  onRunEvaluation: () => Promise<void>;
}

function pct(val: number): string {
  return `${Math.round(val * 100)}%`;
}

export function EvaluationPanel({
  report,
  isRunning,
  error,
  apiKeyConfigured,
  hasDocuments,
  onRunEvaluation,
}: EvaluationPanelProps) {
  return (
    <section className="eval-page scroller" aria-label="Avaliação automatizada do RAG">
      <div className="eval-container">
        <div className="eval-header">
          <div>
            <h2>Suite de Avaliação Automatizada (RAG Eval)</h2>
            <p>
              Mede Recall@K da busca híbrida, Fidelidade ao contexto (LLM-as-a-Judge),
              Relevância e taxa de recusa correta (anti-alucinação).
            </p>
          </div>
          <button
            type="button"
            className="btn btn-primary"
            disabled={isRunning || !apiKeyConfigured || !hasDocuments}
            onClick={() => void onRunEvaluation()}
          >
            {isRunning ? <RefreshCw size={16} /> : <Play size={16} />}
            <span>
              {isRunning ? "Executando suite (6 casos)..." : "Executar Suite de Avaliação"}
            </span>
          </button>
        </div>

        {(!apiKeyConfigured || !hasDocuments) && (
          <div className="banner warning">
            <span>
              {!apiKeyConfigured
                ? "Configure GOOGLE_API_KEY no arquivo .env para executar a avaliação com Gemini."
                : "Carregue os documentos de exemplo na aba Chat RAG antes de rodar a suite."}
            </span>
          </div>
        )}

        {error && (
          <div className="banner danger" role="alert">
            <span>{error}</span>
          </div>
        )}

        {!report ? (
          <div className="banner">
            <span>
              Nenhuma execução registrada ainda. Carregue os documentos de exemplo e
              clique em <strong>Executar Suite de Avaliação</strong> para gerar métricas
              reais.
            </span>
          </div>
        ) : (
          <>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">Recall@K Híbrido</div>
                <div className="kpi-value">{pct(report.avg_recall_at_k)}</div>
                <div className="kpi-sub">Chroma + BM25 RRF</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Faithfulness</div>
                <div className="kpi-value">{pct(report.avg_faithfulness)}</div>
                <div className="kpi-sub">Fidelidade às fontes</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Relevância</div>
                <div className="kpi-value">{pct(report.avg_answer_relevance)}</div>
                <div className="kpi-sub">Cobertura da pergunta</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Anti-Alucinação</div>
                <div className="kpi-value">{pct(report.abstention_accuracy)}</div>
                <div className="kpi-sub">Recusa sem evidência</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Latência Média</div>
                <div className="kpi-value">
                  {(report.avg_latency_ms / 1000).toFixed(2)}s
                </div>
                <div className="kpi-sub">{report.model}</div>
              </div>
            </div>

            <div className="table-card">
              <div className="table-scroll">
                <table className="eval-table">
                  <thead>
                    <tr>
                      <th>Caso</th>
                      <th>Pergunta</th>
                      <th>Fontes Recuperadas</th>
                      <th>Recall@K</th>
                      <th>Fidelidade</th>
                      <th>Relevância</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {report.cases.map((item) => (
                      <tr key={item.id}>
                        <td>
                          <code>{item.id}</code>
                        </td>
                        <td>
                          <div>{item.question}</div>
                          <div
                            style={{
                              marginTop: "0.35rem",
                              fontSize: "0.78rem",
                              color: "var(--text-muted)",
                            }}
                          >
                            {item.answer_preview}
                          </div>
                        </td>
                        <td>
                          {item.retrieved_sources.length > 0
                            ? item.retrieved_sources.join(", ")
                            : "—"}
                        </td>
                        <td>{pct(item.recall_at_k)}</td>
                        <td>{pct(item.faithfulness)}</td>
                        <td>{pct(item.answer_relevance)}</td>
                        <td>
                          {item.abstention_passed !== null ? (
                            <span
                              className={`badge ${
                                item.abstention_passed ? "success" : "danger"
                              }`}
                            >
                              {item.abstention_passed
                                ? "Recusa correta"
                                : "Falhou recusa"}
                            </span>
                          ) : (
                            <span
                              className={`badge ${
                                item.is_grounded ? "success" : "warning"
                              }`}
                            >
                              {item.is_grounded ? "Fundamentado" : "Sem contexto"}
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
