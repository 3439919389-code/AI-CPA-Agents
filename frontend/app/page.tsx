"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { ChatMessage, WorkflowResult, AgentType, UploadedFile } from "@/types";
import { generateId } from "@/lib/utils";
import { useStream } from "@/hooks/use-stream";
import { Sidebar } from "@/components/sidebar";
import { ChatArea } from "@/components/chat-area";
import { ChatInput } from "@/components/chat-input";
import { SourcePanel } from "@/components/source-panel";
import { WorkflowTrace } from "@/components/workflow-trace";
import { PanelRightOpen, PanelRightClose } from "lucide-react";
import { cn } from "@/lib/utils";

export default function Home() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [selectedFile, setSelectedFile] = useState<UploadedFile | null>(null);
  const [activeAgent, setActiveAgent] = useState<AgentType>("technical");
  const [rightPanel, setRightPanel] = useState<"sources" | "trace" | null>(null);
  const [latestSources, setLatestSources] = useState<WorkflowResult["sources"]>([]);
  const [latestTrace, setLatestTrace] = useState<WorkflowResult["trace"] | null>(null);
  const [latestMethod, setLatestMethod] = useState("");
  const [latestChunkCount, setLatestChunkCount] = useState(0);
  const [chatCount, setChatCount] = useState(0);

  const {
    isStreaming,
    tokens,
    currentStage,
    statusMessage,
    result,
    error,
    start,
    stop,
  } = useStream();

  const assistantMsgRef = useRef<string | null>(null);

  // Sync streaming tokens into the assistant message
  useEffect(() => {
    const id = assistantMsgRef.current;
    if (!id || !tokens) return;
    setMessages((prev) =>
      prev.map((m) => (m.id === id ? { ...m, content: tokens } : m))
    );
  }, [tokens]);

  // On stream complete, finalize the assistant message with full metadata
  useEffect(() => {
    if (!result) return;
    const id = assistantMsgRef.current;
    if (!id) return;

    setMessages((prev) =>
      prev.map((m) =>
        m.id === id
          ? {
              ...m,
              content: result.answer,
              sources: result.sources,
              agent_name: result.agent_name,
              task_type: result.task_type,
              method: result.method,
              trace: result.trace,
            }
          : m
      )
    );
    setLatestSources(result.sources || []);
    setLatestTrace(result.trace || null);
    setLatestMethod(result.method || "");
    setLatestChunkCount(result.chunk_count || 0);
    assistantMsgRef.current = null;
  }, [result]);

  const sendQuery = useCallback(
    (query: string) => {
      if (!selectedFile || isStreaming) return;

      const userMsg: ChatMessage = {
        id: generateId(),
        role: "user",
        content: query,
        timestamp: Date.now(),
      };

      const assistantId = generateId();
      assistantMsgRef.current = assistantId;

      const assistantMsg: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        timestamp: Date.now(),
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setLatestSources([]);
      setLatestTrace(null);
      setLatestMethod("");
      setLatestChunkCount(0);
      setRightPanel("sources");
      setChatCount((c) => c + 1);

      start(selectedFile.path, query);
    },
    [selectedFile, isStreaming, start]
  );

  const handleExampleClick = useCallback(
    (query: string, agent: AgentType) => {
      setActiveAgent(agent);
      sendQuery(query);
    },
    [sendQuery]
  );

  const handleNewChat = useCallback(() => {
    setMessages([]);
    setLatestSources([]);
    setLatestTrace(null);
    setRightPanel(null);
    stop();
  }, [stop]);

  const handleFileSelect = useCallback((file: UploadedFile) => {
    setSelectedFile(file);
  }, []);

  const handleClearFile = useCallback(() => {
    setSelectedFile(null);
  }, []);

  return (
    <div className="flex h-screen overflow-hidden">
      <Sidebar
        selectedFile={selectedFile}
        onFileSelect={handleFileSelect}
        onNewChat={handleNewChat}
        chatCount={chatCount}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <ChatArea
          messages={messages}
          isStreaming={isStreaming}
          error={error}
          onAgentSelect={setActiveAgent}
          activeAgent={activeAgent}
          onExampleClick={handleExampleClick}
        />
        <ChatInput
          onSend={sendQuery}
          onStop={stop}
          isStreaming={isStreaming}
          selectedFile={selectedFile}
          onClearFile={handleClearFile}
          disabled={!selectedFile}
        />
      </div>

      {/* Right panel */}
      <div
        className={cn(
          "flex-shrink-0 border-l border-border bg-card transition-all duration-300 overflow-hidden",
          rightPanel ? "w-80" : "w-0 border-l-0"
        )}
      >
        <div className="w-80 h-full flex flex-col">
          <div className="flex items-center justify-between px-4 py-3 border-b border-border">
            <div className="flex items-center gap-2">
              <button
                onClick={() =>
                  setRightPanel(rightPanel === "sources" ? "trace" : "sources")
                }
                className={cn(
                  "text-xs px-2 py-1 rounded transition-colors",
                  rightPanel === "sources"
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                Sources
              </button>
              <button
                onClick={() =>
                  setRightPanel(rightPanel === "trace" ? "sources" : "trace")
                }
                className={cn(
                  "text-xs px-2 py-1 rounded transition-colors",
                  rightPanel === "trace"
                    ? "bg-secondary text-foreground"
                    : "text-muted-foreground hover:text-foreground"
                )}
              >
                Trace
              </button>
            </div>
            <button
              onClick={() => setRightPanel(null)}
              className="p-1 hover:bg-secondary rounded transition-colors"
            >
              <PanelRightClose className="h-4 w-4 text-muted-foreground" />
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-4">
            {rightPanel === "sources" && (
              <SourcePanel sources={latestSources} isStreaming={isStreaming} />
            )}
            {rightPanel === "trace" && (
              <WorkflowTrace
                trace={latestTrace}
                method={latestMethod}
                chunkCount={latestChunkCount}
                currentStage={currentStage}
                statusMessage={statusMessage}
                isStreaming={isStreaming}
                error={error}
              />
            )}
          </div>
        </div>
      </div>

      {/* Toggle when panel closed but data exists */}
      {!rightPanel && (latestSources.length > 0 || latestTrace) && (
        <button
          onClick={() => setRightPanel("sources")}
          className="absolute right-4 top-4 p-2 rounded-lg border border-border bg-card hover:bg-secondary transition-colors z-10"
        >
          <PanelRightOpen className="h-4 w-4 text-muted-foreground" />
        </button>
      )}
    </div>
  );
}
