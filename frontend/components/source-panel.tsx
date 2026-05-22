"use client";

import type { SourceDoc } from "@/types";
import { cn } from "@/lib/utils";
import { FileText, Zap } from "lucide-react";

interface SourcePanelProps {
  sources: SourceDoc[];
  isStreaming: boolean;
}

export function SourcePanel({ sources, isStreaming }: SourcePanelProps) {
  if (sources.length === 0 && !isStreaming) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-muted-foreground/40 gap-2 p-8">
        <FileText className="h-8 w-8" />
        <p className="text-xs text-center">Sources will appear here after retrieval</p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between px-1">
        <h3 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
          Sources ({sources.length})
        </h3>
        {isStreaming && (
          <span className="text-[10px] text-muted-foreground animate-pulse">
            streaming...
          </span>
        )}
      </div>
      <div className="space-y-2">
        {sources.map((source, i) => (
          <div
            key={i}
            className={cn(
              "rounded-lg border border-border bg-card p-3 text-xs animate-fade-in",
              "hover:border-primary/20 transition-colors"
            )}
            style={{ animationDelay: `${i * 50}ms` }}
          >
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-[10px] text-muted-foreground font-medium">
                Chunk {i + 1}
              </span>
              <div className="flex items-center gap-2">
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-secondary text-muted-foreground">
                  BM25: {typeof source.score === "number" ? source.score.toFixed(3) : "-"}
                </span>
                {source.rerank_score != null && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-400/10 text-amber-400 flex items-center gap-1">
                    <Zap className="h-2.5 w-2.5" />
                    {source.rerank_score.toFixed(3)}
                  </span>
                )}
              </div>
            </div>
            <p className="text-muted-foreground leading-relaxed line-clamp-4">
              {source.text}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
