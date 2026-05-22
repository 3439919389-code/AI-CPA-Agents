"use client";

import { useEffect, useRef } from "react";
import { Sparkles, ArrowRight } from "lucide-react";
import type { ChatMessage as ChatMessageType, AgentType } from "@/types";
import { AGENT_LABELS } from "@/types";
import { ChatMessage } from "./chat-message";
import { AgentCard } from "./agent-badge";

interface ChatAreaProps {
  messages: ChatMessageType[];
  isStreaming: boolean;
  error: string | null;
  onAgentSelect: (agent: AgentType) => void;
  activeAgent: AgentType;
  onExampleClick: (query: string, agent: AgentType) => void;
}

const EXAMPLE_QUERIES = [
  { label: "技术问答", query: "这个系统的主要技术栈是什么？", agent: "technical" as const },
  { label: "SWOT 分析", query: "分析这个产品的优势、劣势、机会和威胁", agent: "swot" as const },
  { label: "市场调研", query: "这个产品在市场中的竞争格局如何？", agent: "market" as const },
  { label: "生成报告", query: "生成一份完整的产品分析报告", agent: "report" as const },
];

export function ChatArea({
  messages,
  isStreaming,
  error,
  onAgentSelect,
  activeAgent,
  onExampleClick,
}: ChatAreaProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center p-8">
        <div className="max-w-md w-full space-y-8">
          <div className="text-center space-y-2">
            <div className="inline-flex items-center justify-center h-12 w-12 rounded-2xl bg-primary/10 mb-2">
              <Sparkles className="h-6 w-6 text-primary" />
            </div>
            <h2 className="text-lg font-semibold">CPA Agent System</h2>
            <p className="text-sm text-muted-foreground">
              Upload a document and ask questions. The AI will analyze it using
              the best strategy for your query.
            </p>
          </div>

          {/* Agent selector */}
          <div className="space-y-1">
            <p className="text-xs text-muted-foreground font-medium px-1">
              Select Agent
            </p>
            <div className="grid grid-cols-2 gap-1.5">
              {(Object.keys(AGENT_LABELS) as AgentType[]).map((key) => (
                <AgentCard
                  key={key}
                  agentName={key}
                  isActive={activeAgent === key}
                  onClick={() => onAgentSelect(key)}
                />
              ))}
            </div>
          </div>

          {/* Example queries */}
          <div className="space-y-1.5">
            <p className="text-xs text-muted-foreground font-medium px-1">
              Try asking
            </p>
            {EXAMPLE_QUERIES.map((eq) => (
              <button
                key={eq.query}
                onClick={() => onExampleClick(eq.query, eq.agent)}
                className="w-full flex items-center gap-2 px-3 py-2 rounded-lg border border-border hover:bg-secondary/50 text-left text-sm transition-colors group"
              >
                <span className="flex-1 text-muted-foreground group-hover:text-foreground transition-colors">
                  {eq.query}
                </span>
                <span className="text-[10px] text-muted-foreground/50 bg-secondary px-1.5 py-0.5 rounded">
                  {eq.label}
                </span>
                <ArrowRight className="h-3.5 w-3.5 text-muted-foreground/30 group-hover:text-muted-foreground transition-colors" />
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div ref={scrollRef} className="flex-1 overflow-y-auto">
      <div className="max-w-3xl mx-auto px-4 py-6 space-y-6">
        {messages.map((msg) => (
          <ChatMessage
            key={msg.id}
            message={msg}
            isStreaming={
              isStreaming &&
              msg.role === "assistant" &&
              msg.id === messages[messages.length - 1].id
            }
          />
        ))}

        {error && (
          <div className="flex items-center gap-2 px-4 py-3 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-sm">
            <span>{error}</span>
          </div>
        )}

        <div ref={bottomRef} />
      </div>
    </div>
  );
}
