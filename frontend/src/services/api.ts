import type {
  ChatResponse,
  DocumentInfo,
  EvalReport,
  HealthResponse,
  StreamEvent,
} from "../types/api";

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") {
      return data.detail;
    }
  } catch {
    // Ignore JSON parse error
  }
  return `Erro HTTP ${res.status} ao comunicar com o backend.`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function fetchDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch("/api/documents");
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function uploadDocument(file: File): Promise<DocumentInfo> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/documents/upload", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function loadSampleDocuments(): Promise<DocumentInfo[]> {
  const res = await fetch("/api/documents/load-samples", {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function deleteDocument(docId: string): Promise<void> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
}

export async function askQuestion(
  question: string,
  docIds?: string[]
): Promise<ChatResponse> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      doc_ids: docIds && docIds.length > 0 ? docIds : null,
    }),
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function streamQuestion(
  question: string,
  docIds: string[] | undefined,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      question,
      doc_ids: docIds && docIds.length > 0 ? docIds : null,
    }),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }
  if (!res.body) {
    throw new Error("Stream indisponível na resposta do servidor.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      const lines = frame
        .split("\n")
        .map((line) => line.trim())
        .filter((line) => line.startsWith("data:"));

      for (const line of lines) {
        const jsonStr = line.slice(5).trim();
        if (!jsonStr) continue;
        const parsed = JSON.parse(jsonStr) as StreamEvent;
        onEvent(parsed);
      }
    }
  }

  if (buffer.trim().startsWith("data:")) {
    const jsonStr = buffer.trim().slice(5).trim();
    if (jsonStr) {
      onEvent(JSON.parse(jsonStr) as StreamEvent);
    }
  }
}

export async function fetchLatestEvaluation(): Promise<EvalReport | null> {
  const res = await fetch("/api/evaluation/latest");
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}

export async function runEvaluationSuite(): Promise<EvalReport> {
  const res = await fetch("/api/evaluation/run", {
    method: "POST",
  });
  if (!res.ok) throw new Error(await parseErrorDetail(res));
  return res.json();
}
