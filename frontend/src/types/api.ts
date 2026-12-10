export interface HealthResponse {
  status: "ok";
  api_key_configured: boolean;
  chat_model: string;
  embedding_model: string;
  documents_count: number;
  chunks_count: number;
}

export interface DocumentInfo {
  doc_id: string;
  filename: string;
  file_type: string;
  page_count: number;
  chunk_count: number;
  size_bytes: number;
  uploaded_at: string;
}

export interface Citation {
  index: number;
  chunk_id: string;
  doc_id: string;
  filename: string;
  page: number;
  chunk_index: number;
  excerpt: string;
  content: string;
  dense_rank: number | null;
  sparse_rank: number | null;
  rrf_score: number;
  search_sources: string[];
}

export interface TraceStep {
  step: string;
  label: string;
  detail: string;
}

export interface ChatResponse {
  answer: string;
  rewritten_query: string;
  is_grounded: boolean;
  citations: Citation[];
  trace: TraceStep[];
  latency_ms: number;
}

export interface EvalCaseResult {
  id: string;
  question: string;
  expected_sources: string[];
  retrieved_sources: string[];
  recall_at_k: number;
  faithfulness: number;
  answer_relevance: number;
  abstention_passed: boolean | null;
  is_grounded: boolean;
  latency_ms: number;
  answer_preview: string;
}

export interface EvalReport {
  run_at: string;
  model: string;
  embedding_model: string;
  total_cases: number;
  avg_recall_at_k: number;
  avg_faithfulness: floatOrNumber;
  avg_answer_relevance: floatOrNumber;
  abstention_accuracy: number;
  avg_latency_ms: number;
  cases: EvalCaseResult[];
}

type floatOrNumber = number;

export type StreamEvent =
  | { type: "step"; step: string; label: string; detail: string }
  | { type: "citations"; citations: Citation[] }
  | { type: "token"; text: string }
  | {
      type: "done";
      is_grounded: boolean;
      rewritten_query: string;
      latency_ms: number;
      trace: TraceStep[];
    }
  | { type: "error"; message: string };
