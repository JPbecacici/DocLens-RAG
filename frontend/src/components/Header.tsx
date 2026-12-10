import { useEffect, useState } from "react";
import { BarChart3, BookOpenCheck, MessageSquareText, Moon, PanelLeft, Sun } from "lucide-react";
import type { HealthResponse } from "../types/api";

export type ActiveTab = "chat" | "evaluation";

interface HeaderProps {
  activeTab: ActiveTab;
  onChangeTab: (tab: ActiveTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
  mobileDocsOpen: boolean;
  onToggleMobileDocs: () => void;
}

type StoredScheme = "light" | "dark" | null;

function readStoredScheme(): StoredScheme {
  try {
    const val = localStorage.getItem("color-scheme");
    return val === "light" || val === "dark" ? val : null;
  } catch {
    return null;
  }
}

function getSystemIsDark(): boolean {
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export function Header({
  activeTab,
  onChangeTab,
  health,
  healthError,
  mobileDocsOpen,
  onToggleMobileDocs,
}: HeaderProps) {
  const [storedScheme, setStoredScheme] = useState<StoredScheme>(() => readStoredScheme());
  const [systemDark, setSystemDark] = useState<boolean>(() => getSystemIsDark());

  useEffect(() => {
    const mql = window.matchMedia("(prefers-color-scheme: dark)");
    const onMediaChange = (event: MediaQueryListEvent) => {
      setSystemDark(event.matches);
    };
    const onStorage = (event: StorageEvent) => {
      if (event.key === "color-scheme") {
        const next = readStoredScheme();
        setStoredScheme(next);
        const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
        if (meta) {
          meta.content = next ?? "light dark";
        }
      }
    };

    mql.addEventListener("change", onMediaChange);
    window.addEventListener("storage", onStorage);
    return () => {
      mql.removeEventListener("change", onMediaChange);
      window.removeEventListener("storage", onStorage);
    };
  }, []);

  const renderedScheme: "light" | "dark" = storedScheme ?? (systemDark ? "dark" : "light");

  const handleToggleTheme = () => {
    const target: "light" | "dark" = renderedScheme === "dark" ? "light" : "dark";
    const system: "light" | "dark" = systemDark ? "dark" : "light";

    let nextStored: StoredScheme;
    if (target === system) {
      nextStored = null;
      try {
        localStorage.removeItem("color-scheme");
      } catch {
        // Ignore blocked storage
      }
    } else {
      nextStored = target;
      try {
        localStorage.setItem("color-scheme", target);
      } catch {
        // Ignore blocked storage
      }
    }

    setStoredScheme(nextStored);
    const meta = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
    if (meta) {
      meta.content = nextStored ?? "light dark";
    }
  };

  const statusLabel = healthError
    ? "API offline"
    : !health
      ? "Conectando..."
      : health.api_key_configured
        ? `${health.chat_model} · pronto`
        : `${health.chat_model} · sem API key`;

  const dotClass = healthError
    ? "status-dot danger"
    : health && !health.api_key_configured
      ? "status-dot warning"
      : "status-dot";

  return (
    <header className="app-header">
      <div className="brand-group">
        {activeTab === "chat" && (
          <button
            type="button"
            className="icon-btn mobile-docs-toggle"
            onClick={onToggleMobileDocs}
            aria-expanded={mobileDocsOpen}
            aria-label="Alternar painel de documentos"
          >
            <PanelLeft size={18} />
          </button>
        )}
        <div className="brand-logo" aria-hidden="true">
          <BookOpenCheck size={20} />
        </div>
        <div>
          <h1 className="brand-title">DocLens RAG</h1>
          <p className="brand-subtitle">
            Busca Híbrida (Chroma + BM25/RRF) · LangGraph · Gemini
          </p>
        </div>
      </div>

      <div className="header-controls">
        <div className="status-pill" title="Status da API e modelo configurado">
          <span className={dotClass} aria-hidden="true" />
          <span>{statusLabel}</span>
        </div>

        <nav className="nav-tabs" aria-label="Seções principais">
          <button
            type="button"
            className="nav-tab"
            aria-selected={activeTab === "chat"}
            onClick={() => onChangeTab("chat")}
          >
            <MessageSquareText size={16} />
            <span>Chat RAG</span>
          </button>
          <button
            type="button"
            className="nav-tab"
            aria-selected={activeTab === "evaluation"}
            onClick={() => onChangeTab("evaluation")}
          >
            <BarChart3 size={16} />
            <span>Avaliação</span>
          </button>
        </nav>

        <button
          type="button"
          className="icon-btn"
          onClick={handleToggleTheme}
          aria-label={
            renderedScheme === "dark" ? "Mudar para tema claro" : "Mudar para tema escuro"
          }
          title={
            renderedScheme === "dark" ? "Mudar para tema claro" : "Mudar para tema escuro"
          }
        >
          {renderedScheme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
        </button>
      </div>
    </header>
  );
}
