import { cloneElement, Fragment, isValidElement, type ReactNode } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Citation } from "../types/api";

interface MarkdownAnswerProps {
  content: string;
  citations: Citation[];
  onInspectCitation: (citation: Citation) => void;
}

function injectCitations(
  node: ReactNode,
  citationMap: Map<number, Citation>,
  onInspectCitation: (citation: Citation) => void,
  keyPrefix = "md"
): ReactNode {
  if (typeof node === "string") {
    const parts = node.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (!match) {
        return <Fragment key={`${keyPrefix}-${idx}`}>{part}</Fragment>;
      }
      const num = Number(match[1]);
      const cite = citationMap.get(num);
      if (!cite) {
        return <Fragment key={`${keyPrefix}-${idx}`}>{part}</Fragment>;
      }
      return (
        <button
          key={`${keyPrefix}-${idx}`}
          type="button"
          className="cite-chip"
          onClick={() => onInspectCitation(cite)}
          title={`Ver fonte [${num}]: ${cite.filename} (pág. ${cite.page})`}
        >
          [{num}]
        </button>
      );
    });
  }

  if (Array.isArray(node)) {
    return node.map((child, idx) =>
      injectCitations(child, citationMap, onInspectCitation, `${keyPrefix}-${idx}`)
    );
  }

  if (isValidElement<{ children?: ReactNode }>(node)) {
    if (node.type === "code" || node.type === "pre") {
      return node;
    }
    if (node.props.children !== undefined) {
      return cloneElement(
        node,
        { key: node.key ?? keyPrefix },
        injectCitations(node.props.children, citationMap, onInspectCitation, `${keyPrefix}-c`)
      );
    }
    return node;
  }

  return node;
}

export function MarkdownAnswer({
  content,
  citations,
  onInspectCitation,
}: MarkdownAnswerProps) {
  const citationMap = new Map<number, Citation>();
  for (const cite of citations) {
    citationMap.set(cite.index, cite);
  }

  const wrap = (children: ReactNode, prefix: string) =>
    injectCitations(children, citationMap, onInspectCitation, prefix);

  const components: Components = {
    p: ({ children }) => <p>{wrap(children, "p")}</p>,
    li: ({ children }) => <li>{wrap(children, "li")}</li>,
    h1: ({ children }) => <h3>{wrap(children, "h1")}</h3>,
    h2: ({ children }) => <h3>{wrap(children, "h2")}</h3>,
    h3: ({ children }) => <h4>{wrap(children, "h3")}</h4>,
    h4: ({ children }) => <h4>{wrap(children, "h4")}</h4>,
    blockquote: ({ children }) => <blockquote>{wrap(children, "bq")}</blockquote>,
    td: ({ children }) => <td>{wrap(children, "td")}</td>,
    th: ({ children }) => <th>{wrap(children, "th")}</th>,
    table: ({ children }) => (
      <div className="md-table-wrap scroller">
        <table>{children}</table>
      </div>
    ),
    pre: ({ children }) => <pre className="scroller">{children}</pre>,
    a: ({ href, children }) => (
      <a href={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    ),
  };

  return (
    <div className="markdown-body">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {content}
      </ReactMarkdown>
    </div>
  );
}
