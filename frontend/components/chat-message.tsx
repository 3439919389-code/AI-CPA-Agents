"use client";

import type { ChatMessage } from "@/types";
import { cn } from "@/lib/utils";
import { AgentBadge } from "./agent-badge";
import { SourcePanel } from "./source-panel";
import { WorkflowTrace } from "./workflow-trace";
import { User, Bot, ChevronDown, ChevronUp } from "lucide-react";
import { useState, useMemo } from "react";
import ReactMarkdown from "react-markdown";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { oneDark } from "react-syntax-highlighter/dist/esm/styles/prism";

interface ChatMessageProps {
  message: ChatMessage;
  isStreaming: boolean;
}

export function ChatMessage({ message, isStreaming }: ChatMessageProps) {
  const isUser = message.role === "user";
  const [showSources, setShowSources] = useState(false);
  const [showTrace, setShowTrace] = useState(false);

  const hasSources = message.sources && message.sources.length > 0;
  const hasTrace = message.trace != null;

  return (
    <div
      className={cn(
        "flex gap-3 animate-fade-in",
        isUser ? "justify-end" : "justify-start"
      )}
    >
      {/* Avatar */}
      {!isUser && (
        <div className="flex-shrink-0 w-7 h-7 rounded-full bg-secondary flex items-center justify-center mt-1">
          <Bot className="h-3.5 w-3.5 text-muted-foreground" />
        </div>
      )}

      <div className={cn("max-w-[85%] min-w-0", isUser && "order-first")}>
        {/* Meta row */}
        {!isUser && message.agent_name && (
          <div className="mb-1.5">
            <AgentBadge
              agentName={message.agent_name}
              taskType={message.task_type || ""}
              isReranking={false}
              isActive={isStreaming}
            />
          </div>
        )}

        {/* Message bubble */}
        <div
          className={cn(
            "rounded-xl px-4 py-3 text-sm leading-relaxed",
            isUser
              ? "bg-primary text-primary-foreground"
              : "bg-card border border-border"
          )}
        >
          {isUser ? (
            <p className="whitespace-pre-wrap">{message.content}</p>
          ) : (
            <div className="prose prose-sm dark:prose-invert max-w-none">
              <MemoMarkdown content={message.content} />
            </div>
          )}

          {/* Streaming cursor */}
          {isStreaming && !isUser && (
            <span className="inline-block w-2 h-4 ml-0.5 bg-foreground/60 animate-cursor-blink align-text-bottom" />
          )}
        </div>

        {/* Expandable footer: sources & trace */}
        {!isUser && !isStreaming && (hasSources || hasTrace) && (
          <div className="mt-2 space-y-1">
            {hasSources && (
              <button
                onClick={() => setShowSources(!showSources)}
                className="flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground transition-colors"
              >
                {showSources ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
                {message.sources!.length} sources
                {message.method && (
                  <span className="opacity-50">· {message.method}</span>
                )}
              </button>
            )}
            {showSources && message.sources && (
              <div className="pl-3 border-l-2 border-border">
                <SourcePanel
                  sources={message.sources}
                  isStreaming={false}
                />
              </div>
            )}

            {hasTrace && (
              <button
                onClick={() => setShowTrace(!showTrace)}
                className="flex items-center gap-1 text-[10px] text-muted-foreground hover:text-foreground transition-colors"
              >
                {showTrace ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
                Workflow trace
              </button>
            )}
            {showTrace && message.trace && (
              <div className="pl-3 border-l-2 border-border">
                <WorkflowTrace
                  trace={message.trace}
                  method={message.method || ""}
                  chunkCount={message.sources?.length || 0}
                  currentStage="done"
                  statusMessage=""
                  isStreaming={false}
                  error={null}
                />
              </div>
            )}
          </div>
        )}
      </div>

      {/* User avatar */}
      {isUser && (
        <div className="flex-shrink-0 w-7 h-7 rounded-full bg-primary/10 flex items-center justify-center mt-1">
          <User className="h-3.5 w-3.5 text-primary" />
        </div>
      )}
    </div>
  );
}

function MarkdownRenderer({ content }: { content: string }) {
  return (
    <ReactMarkdown
      components={{
        code({ className, children, ...props }) {
          const match = /language-(\w+)/.exec(className || "");
          const codeStr = String(children).replace(/\n$/, "");

          if (match) {
            return (
              <div className="my-2">
                <div className="text-[10px] text-muted-foreground px-3 py-1 bg-secondary/50 rounded-t-md border border-border border-b-0">
                  {match[1]}
                </div>
                <SyntaxHighlighter
                  style={oneDark}
                  language={match[1]}
                  PreTag="div"
                  customStyle={{
                    margin: 0,
                    borderRadius: "0 0 0.5rem 0.5rem",
                    fontSize: "0.75rem",
                  }}
                >
                  {codeStr}
                </SyntaxHighlighter>
              </div>
            );
          }

          return (
            <code
              className="bg-secondary rounded px-1 py-0.5 text-[0.8em] font-mono"
              {...props}
            >
              {children}
            </code>
          );
        },
        table({ children }) {
          return (
            <div className="overflow-x-auto my-2">
              <table className="min-w-full text-xs">{children}</table>
            </div>
          );
        },
        th({ children }) {
          return (
            <th className="border border-border px-3 py-2 text-left font-semibold bg-secondary">
              {children}
            </th>
          );
        },
        td({ children }) {
          return (
            <td className="border border-border px-3 py-2">{children}</td>
          );
        },
        p({ children }) {
          return <p className="my-1.5 leading-relaxed">{children}</p>;
        },
        ul({ children }) {
          return <ul className="my-1.5 pl-4 list-disc space-y-0.5">{children}</ul>;
        },
        ol({ children }) {
          return <ol className="my-1.5 pl-4 list-decimal space-y-0.5">{children}</ol>;
        },
        blockquote({ children }) {
          return (
            <blockquote className="border-l-2 border-primary/30 pl-3 my-2 text-muted-foreground italic">
              {children}
            </blockquote>
          );
        },
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

const MemoMarkdown = ({ content }: { content: string }) => {
  return useMemo(() => <MarkdownRenderer content={content} />, [content]);
};
