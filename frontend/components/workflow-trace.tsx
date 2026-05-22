"use client";

import { cn, formatTime } from "@/lib/utils";
import type { WorkflowTrace, WorkflowStage } from "@/types";
import type { ComponentType, SVGProps } from "react";
import { Timer, Database, Search, GitBranch, CheckCircle2, AlertCircle } from "lucide-react";

type IconComponent = ComponentType<SVGProps<SVGSVGElement> & { className?: string }>;

interface WorkflowTraceProps {
  trace: WorkflowTrace | null;
  method: string;
  chunkCount: number;
  currentStage: WorkflowStage | "";
  statusMessage: string;
  isStreaming: boolean;
  error: string | null;
}

const STAGES: { key: WorkflowStage; label: string; icon: IconComponent }[] = [
  { key: "parsing", label: "Parsing", icon: FileText },
  { key: "chunking", label: "Chunking", icon: GitBranch },
  { key: "embedding", label: "Embedding", icon: Database },
  { key: "searching", label: "Searching", icon: Search },
  { key: "reranking", label: "Reranking", icon: GitBranch },
  { key: "generating", label: "Generating", icon: LoaderIcon },
];

function FileText() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>
      <polyline points="14 2 14 8 20 8"/>
    </svg>
  );
}

function LoaderIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="animate-spin">
      <path d="M21 12a9 9 0 1 1-6.219-8.56"/>
    </svg>
  );
}

export function WorkflowTrace({
  trace,
  method,
  chunkCount,
  currentStage,
  statusMessage,
  isStreaming,
  error,
}: WorkflowTraceProps) {
  return (
    <div className="space-y-3">
      {/* Stage indicators */}
      <div className="space-y-1.5">
        {STAGES.map(({ key, label, icon: Icon }) => {
          const isCurrent = currentStage === key;
          const isDone =
            (key === "parsing" && currentStage && currentStage !== "parsing") ||
            (key === "chunking" && currentStage && !["parsing", "chunking"].includes(currentStage)) ||
            (key === "embedding" && currentStage && ["searching", "reranking", "generating", "done"].includes(currentStage)) ||
            (key === "searching" && currentStage && ["reranking", "generating", "done"].includes(currentStage)) ||
            (key === "reranking" && currentStage && ["generating", "done"].includes(currentStage)) ||
            (key === "generating" && currentStage === "done");

          return (
            <div
              key={key}
              className={cn(
                "flex items-center gap-2 px-2 py-1 rounded text-xs transition-colors",
                isCurrent && "bg-primary/10 text-primary",
                isDone && "text-emerald-400",
                !isCurrent && !isDone && "text-muted-foreground/40"
              )}
            >
              <Icon />
              <span className="flex-1">{label}</span>
              {isCurrent && statusMessage && (
                <span className="text-[10px] opacity-60 animate-pulse">
                  {statusMessage}
                </span>
              )}
              {isDone && <CheckCircle2 className="h-3 w-3" />}
            </div>
          );
        })}
      </div>

      {/* Error display */}
      {error && (
        <div className="flex items-center gap-2 px-3 py-2 rounded-md bg-red-500/10 border border-red-500/20 text-red-400 text-xs">
          <AlertCircle className="h-3.5 w-3.5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Stats */}
      {(trace || chunkCount > 0) && (
        <div className="grid grid-cols-2 gap-2 pt-2 border-t border-border">
          {trace && (
            <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <Timer className="h-3 w-3" />
              <span>{formatTime(trace.total_seconds)}</span>
            </div>
          )}
          {chunkCount > 0 && (
            <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <Database className="h-3 w-3" />
              <span>{chunkCount} chunks</span>
            </div>
          )}
          {method && (
            <div className="flex items-center gap-1.5 text-xs text-muted-foreground col-span-2">
              <Search className="h-3 w-3" />
              <span className="truncate">{method}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
