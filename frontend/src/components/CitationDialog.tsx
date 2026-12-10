import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import type { Citation } from "../types/api";

interface CitationDialogProps {
  citation: Citation | null;
  onClose: () => void;
}

export function CitationDialog({ citation, onClose }: CitationDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (citation && !dialog.open) {
      dialog.showModal();
    } else if (!citation && dialog.open) {
      dialog.close();
    }
  }, [citation]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      dialog.returnValue = "";
      onClose();
    };
    dialog.addEventListener("close", handleClose);

    // Fallback for browsers lacking `closedby="any"` light dismiss
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };

    if (!("closedBy" in HTMLDialogElement.prototype)) {
      dialog.addEventListener("pointerdown", onPointerDown);
      dialog.addEventListener("pointerup", onPointerUp);
    }

    return () => {
      dialog.removeEventListener("close", handleClose);
      dialog.removeEventListener("pointerdown", onPointerDown);
      dialog.removeEventListener("pointerup", onPointerUp);
    };
  }, [onClose]);

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      aria-labelledby="citation-dialog-title"
      {...({ closedby: "any" } as Record<string, string>)}
    >
      {citation && (
        <>
          <div className="dialog-header">
            <h1 id="citation-dialog-title" className="dialog-title">
              Fonte [{citation.index}] — {citation.filename}
            </h1>
            <button
              type="button"
              className="icon-btn"
              onClick={() => dialogRef.current?.close()}
              aria-label="Fechar inspetor de citação"
            >
              <X size={18} />
            </button>
          </div>

          <div className="dialog-body scroller">
            <div className="metrics-grid">
              <div className="metric-box">
                <div className="metric-box-label">Página / Chunk</div>
                <div className="metric-box-value">
                  Pág. {citation.page} · #{citation.chunk_index + 1}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-box-label">Ranking Vetorial</div>
                <div className="metric-box-value">
                  {citation.dense_rank ? `#${citation.dense_rank}` : "—"}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-box-label">Ranking BM25</div>
                <div className="metric-box-value">
                  {citation.sparse_rank ? `#${citation.sparse_rank}` : "—"}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-box-label">Score RRF</div>
                <div className="metric-box-value">{citation.rrf_score.toFixed(4)}</div>
              </div>
            </div>

            <div className="sidebar-section-header">
              <span className="sidebar-section-title">Trecho indexado</span>
              <span className="badge accent">
                {citation.search_sources.join(" + ") || "hybrid"}
              </span>
            </div>

            <div className="citation-content-box">{citation.content}</div>
          </div>

          <div className="dialog-footer">
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => dialogRef.current?.close()}
            >
              Fechar
            </button>
          </div>
        </>
      )}
    </dialog>
  );
}
