# DocLens RAG — Assistente de Documentos com Busca Híbrida e Avaliação

Aplicação full-stack de **Retrieval-Augmented Generation (RAG)** construída para portfólio com **LangChain**, **LangGraph**, **Google Gemini (`gemini-4-hydrogen` + `gemini-embedding-001`)**, **ChromaDB**, **BM25 (Reciprocal Rank Fusion)**, **FastAPI** e **React + TypeScript**.

O foco do projeto é ir além do RAG básico de tutorial, oferecendo busca híbrida real (semântica + lexical), validação de contexto anti-alucinação em grafo de estados, streaming em tempo real via SSE com citações rastreáveis e uma suíte automatizada de avaliação (*Recall@K*, *Faithfulness*, *Relevância* e *Anti-Alucinação*).

---

## Demonstração

![DocLens RAG — Interface de Chat com Busca Híbrida e Citações](docs/screenshots/chat-rag.jpg)

*Execução real exibindo as etapas do LangGraph (`Reescrevendo consulta` → `Busca híbrida` → `Validando evidências` → `Gerando resposta citada`), selo de fundamentação, query otimizada, resposta em Markdown formatado, chips clicáveis `[1]` e score RRF.*

---

## Resultados da Avaliação Automatizada (Benchmark)

Execução da suíte em `backend/app/evaluation/dataset.json` (6 casos sobre `sample_docs/` utilizando `gemini-4-hydrogen` na geração, `gemini-3.5-flash-lite` nos nós auxiliares e `models/gemini-embedding-001` nos embeddings):

| Métrica | Resultado | Escopo |
|---|---|---|
| **Recall@K Híbrido** | **100%** (`1.0`) | Recuperação da fonte esperada via Chroma + BM25 RRF |
| **Faithfulness (Fidelidade)** | **100%** (`1.0`) | Respostas 100% suportadas pelo contexto recuperado (LLM-as-a-Judge) |
| **Answer Relevance** | **100%** (`1.0`) | Aderência direta à pergunta do usuário |
| **Anti-Alucinação (Abstention)** | **100%** (`1.0`) | Recusa segura quando os documentos não possuem evidência |
| **Latência Média** | **11,41 s** (`11408.05 ms`) | Pipeline completo (rewrite + busca híbrida + validação + geração) |

<details>
<summary>Detalhamento dos 6 casos avaliados</summary>

| Caso | Pergunta | Recall@K | Fidelidade | Relevância | Latência | Status |
|---|---|---|---|---|---|---|
| `eval-01` | Código do documento e horário core (`politica_trabalho_remoto.md`) | `100%` | `100%` | `100%` | `11,11 s` | Fundamentado |
| `eval-02` | Auxílio home office, internet e ergonomia (`politica_trabalho_remoto.md`) | `100%` | `100%` | `100%` | `12,62 s` | Fundamentado |
| `eval-03` | Trabalho temporário no exterior (`politica_trabalho_remoto.md`) | `100%` | `100%` | `100%` | `11,87 s` | Fundamentado |
| `eval-04` | Circuit breaker e estado half-open (`guia_arquitetura_microsservicos.md`) | `100%` | `100%` | `100%` | `14,98 s` | Fundamentado |
| `eval-05` | SLA Tier-1 e tópico DLQ (`guia_arquitetura_microsservicos.md`) | `100%` | `100%` | `100%` | `9,93 s` | Fundamentado |
| `eval-06` | Plano de stock options (fora dos documentos) | `100%` | `100%` | `100%` | `7,94 s` | Recusa correta |

</details>

---

## Arquitetura do Sistema

```mermaid
flowchart LR
    U["Pergunta do Usuário"] --> RW["1. Query Rewrite (LangGraph)"]
    RW --> D["2a. Busca Vetorial (ChromaDB)"]
    RW --> S["2b. Busca Lexical (BM25)"]
    D --> RRF["Reciprocal Rank Fusion (RRF)"]
    S --> RRF
    RRF --> GR["3. Context Grader (Validação)"]
    GR -->|"Evidência suficiente"| GEN["4a. Geração Streaming + Citações [n]"]
    GR -->|"Sem evidência suficiente"| REF["4b. Recusa Segura (Anti-Alucinação)"]
```

---

## Stack Tecnológica

| Camada | Tecnologias |
|---|---|
| **LLM & Embeddings** | Google Gemini (`gemini-4-hydrogen` com `thinking_level=low` na geração, `gemini-3.5-flash-lite` nos nós auxiliares e `models/gemini-embedding-001`) via `langchain-google-genai` |
| **Orquestração Agentic** | LangGraph `StateGraph` (Reescrita de Query -> Busca Híbrida -> Validação -> Geração/Recusa) |
| **Busca Híbrida** | ChromaDB (vetorial densa) + `rank-bm25` com normalização Unicode/PT-BR + **Reciprocal Rank Fusion** |
| **Backend API** | Python 3.13, FastAPI, Pydantic v2, Server-Sent Events (SSE), `pypdf` |
| **Frontend Web** | React 19, TypeScript, Vite, CSS tokens (`light-dark()`), modais nativos `<dialog>` |
| **Avaliação & Testes** | `RAGEvaluator` (Recall@K + LLM-as-a-Judge) e `pytest` offline com dublês determinísticos |

---

## Funcionalidades Principais

- **Ingestão Multi-formato:** Upload de `.pdf`, `.md` e `.txt` via drag-and-drop ou botão *Carregar exemplos* (`sample_docs/`), preservando `doc_id`, nome do arquivo, página e índice de chunk.
- **Busca Híbrida Sincronizada:** Índice vetorial persistente no ChromaDB combinado com índice BM25 persistido via manifesto JSON, garantindo remoção limpa e consistência após reinicializações.
- **Pipeline LangGraph Transparente:** Cada resposta exibe os passos executados em tempo real, a consulta reescrita e um selo indicando se há evidência suficiente nos documentos.
- **Inspetor de Citações:** Chips clicáveis `[1]`, `[2]` na resposta abrem o trecho original indexado com o detalhamento de ranking vetorial, ranking BM25 e score RRF.
- **Avaliação Automatizada:** Aba dedicada no frontend e runner CLI para medir métricas objetivas sobre o conjunto de testes em `backend/app/evaluation/dataset.json`.

---

## Como Rodar Localmente

### 1. Configurar variáveis de ambiente

Copie `.env.example` para `.env` na raiz do projeto e informe sua chave do Google AI Studio:

```bash
cp .env.example .env
# Edite GOOGLE_API_KEY=... no arquivo .env
```

### 2. Iniciar o Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

> Em Linux/macOS, ative com `source .venv/bin/activate`.

### 3. Iniciar o Frontend (React + Vite)

Em outro terminal:

```powershell
cd frontend
npm install
npm run dev
```

Acesse `http://localhost:5173`.

### Alternativa via Docker Compose

```bash
docker compose up --build
```

---

## Endpoints Principais da API

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/api/health` | Status da API, configuração de chave e contadores de índice |
| `GET` | `/api/documents` | Lista documentos indexados |
| `POST` | `/api/documents/upload` | Faz upload e indexa arquivo `.pdf`, `.md` ou `.txt` |
| `POST` | `/api/documents/load-samples` | Carrega os documentos de exemplo de `sample_docs/` |
| `DELETE` | `/api/documents/{doc_id}` | Remove documento do ChromaDB, BM25 e armazenamento |
| `POST` | `/api/chat` | Executa consulta RAG síncrona |
| `POST` | `/api/chat/stream` | Executa consulta RAG com streaming SSE (etapas, citações e tokens) |
| `GET` | `/api/evaluation/latest` | Retorna o último relatório de avaliação salvo |
| `POST` | `/api/evaluation/run` | Executa a suíte completa de avaliação RAG |

---

## Testes e Avaliação

Para rodar toda a suíte de testes unitários e de API (funciona 100% offline com mocks determinísticos):

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

Para executar a suíte de avaliação contra a API Gemini configurada no `.env`:

```powershell
cd backend
.\.venv\Scripts\python.exe -m app.evaluation.evaluator
```
