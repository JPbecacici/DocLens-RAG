import { useEffect, useRef, useState } from "react";
import { FileText, Loader2, Sparkles, Trash2, UploadCloud } from "lucide-react";
import type { DocumentInfo } from "../types/api";

interface DocumentSidebarProps {
  documents: DocumentInfo[];
  selectedDocIds: string[];
  onToggleDocFilter: (docId: string) => void;
  onClearFilter: () => void;
  onUploadFiles: (files: FileList | File[]) => Promise<void>;
  onLoadSamples: () => Promise<void>;
  onDeleteDocument: (docId: string) => Promise<void>;
  isUploading: boolean;
  isLoadingSamples: boolean;
  uploadError: string | null;
  collapsedMobile: boolean;
}

export function DocumentSidebar({
  documents,
  selectedDocIds,
  onToggleDocFilter,
  onClearFilter,
  onUploadFiles,
  onLoadSamples,
  onDeleteDocument,
  isUploading,
  isLoadingSamples,
  uploadError,
  collapsedMobile,
}: DocumentSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const confirmDialogRef = useRef<HTMLDialogElement>(null);
  const [dragging, setDragging] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<DocumentInfo | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

  useEffect(() => {
    const dialog = confirmDialogRef.current;
    if (!dialog) return;

    if (pendingDelete && !dialog.open) {
      dialog.showModal();
    } else if (!pendingDelete && dialog.open) {
      dialog.close();
    }
  }, [pendingDelete]);

  useEffect(() => {
    const dialog = confirmDialogRef.current;
    if (!dialog) return;
    const handleClose = () => {
      dialog.returnValue = "";
      setPendingDelete(null);
    };
    dialog.addEventListener("close", handleClose);
    return () => dialog.removeEventListener("close", handleClose);
  }, []);

  const handleConfirmDelete = async () => {
    if (!pendingDelete) return;
    setIsDeleting(true);
    try {
      await onDeleteDocument(pendingDelete.doc_id);
      confirmDialogRef.current?.close();
    } finally {
      setIsDeleting(false);
    }
  };

  return (
    <aside
      className={`sidebar scroller ${collapsedMobile ? "collapsed-mobile" : ""}`}
      aria-label="Base de conhecimento"
    >
      <div className="sidebar-section-header">
        <h2 className="sidebar-section-title">Documentos Indexados ({documents.length})</h2>
        {selectedDocIds.length > 0 && (
          <button type="button" className="btn btn-sm" onClick={onClearFilter}>
            Limpar filtro ({selectedDocIds.length})
          </button>
        )}
      </div>

      <div
        className={`upload-zone ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (e.dataTransfer.files.length > 0) {
            void onUploadFiles(e.dataTransfer.files);
          }
        }}
      >
        <UploadCloud size={24} style={{ color: "var(--accent)" }} />
        <p className="upload-zone-title">Envie PDF, Markdown ou TXT</p>
        <p className="upload-zone-hint">
          Chunking automático + ChromaDB + índice BM25
        </p>
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.md,.txt"
          multiple
          className="sr-only"
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              void onUploadFiles(e.target.files);
              e.target.value = "";
            }
          }}
        />
        <div className="sidebar-actions">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={isUploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {isUploading ? <Loader2 size={14} className="spin" /> : null}
            <span>{isUploading ? "Indexando..." : "Selecionar arquivo"}</span>
          </button>
          <button
            type="button"
            className="btn btn-sm"
            disabled={isLoadingSamples}
            onClick={() => void onLoadSamples()}
          >
            <Sparkles size={14} />
            <span>{isLoadingSamples ? "Carregando..." : "Carregar exemplos"}</span>
          </button>
        </div>
      </div>

      {uploadError && (
        <div className="banner danger" role="alert">
          <span>{uploadError}</span>
        </div>
      )}

      {documents.length === 0 ? (
        <div className="banner">
          <span>
            Nenhum documento indexado ainda. Clique em <strong>Carregar exemplos</strong>{" "}
            ou envie seus próprios arquivos.
          </span>
        </div>
      ) : (
        <ul className="doc-list">
          {documents.map((doc) => {
            const checked = selectedDocIds.includes(doc.doc_id);
            return (
              <li key={doc.doc_id} className="doc-item">
                <label className="doc-item-check">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={() => onToggleDocFilter(doc.doc_id)}
                    aria-label={`Filtrar busca para ${doc.filename}`}
                  />
                  <div className="doc-info">
                    <span className="doc-name" title={doc.filename}>
                      <FileText
                        size={13}
                        style={{ display: "inline", marginRight: "0.3rem", verticalAlign: "-2px" }}
                      />
                      {doc.filename}
                    </span>
                    <div className="doc-meta">
                      <span className="badge">{doc.file_type.toUpperCase()}</span>
                      <span>{doc.page_count} pág.</span>
                      <span>{doc.chunk_count} chunks</span>
                    </div>
                  </div>
                </label>
                <button
                  type="button"
                  className="doc-delete-btn"
                  onClick={() => setPendingDelete(doc)}
                  aria-label={`Excluir ${doc.filename}`}
                  title={`Excluir ${doc.filename}`}
                >
                  <Trash2 size={15} />
                </button>
              </li>
            );
          })}
        </ul>
      )}

      <dialog
        ref={confirmDialogRef}
        className="app-dialog sm"
        aria-labelledby="delete-dialog-title"
      >
        {pendingDelete && (
          <>
            <div className="dialog-header">
              <h1 id="delete-dialog-title" className="dialog-title">
                Remover documento?
              </h1>
            </div>
            <div className="dialog-body">
              <p style={{ margin: 0 }}>
                Isso removerá <strong>{pendingDelete.filename}</strong> ({pendingDelete.chunk_count}{" "}
                chunks) do índice vetorial ChromaDB e do índice BM25.
              </p>
            </div>
            <div className="dialog-footer">
              <button
                type="button"
                className="btn"
                autoFocus
                disabled={isDeleting}
                onClick={() => confirmDialogRef.current?.close()}
              >
                Cancelar
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={isDeleting}
                onClick={() => void handleConfirmDelete()}
              >
                {isDeleting ? "Removendo..." : "Remover"}
              </button>
            </div>
          </>
        )}
      </dialog>
    </aside>
  );
}
