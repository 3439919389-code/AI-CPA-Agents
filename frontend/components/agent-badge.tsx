"use client";

import { cn } from "@/lib/utils";
import type { AgentType } from "@/types";
import { AGENT_LABELS, AGENT_DESCRIPTIONS } from "@/types";
import {
  Cpu,
  FileText,
  TrendingUp,
  BarChart3,
  Loader2,
} from "lucide-react";

const AGENT_ICONS: Record<AgentType, typeof Cpu> = {
  technical: Cpu,
  report: FileText,
  swot: TrendingUp,
  market: BarChart3,
};

const AGENT_COLORS: Record<AgentType, string> = {
  technical: "text-blue-400 bg-blue-400/10 border-blue-400/20",
  report: "text-emerald-400 bg-emerald-400/10 border-emerald-400/20",
  swot: "text-amber-400 bg-amber-400/10 border-amber-400/20",
  market: "text-purple-400 bg-purple-400/10 border-purple-400/20",
};

interface AgentBadgeProps {
  agentName: string;
  taskType: string;
  isReranking: boolean;
  isActive: boolean;
}

export function AgentBadge({ agentName, taskType, isReranking, isActive }: AgentBadgeProps) {
  const type = (agentName || "technical") as AgentType;
  const Icon = AGENT_ICONS[type] || Cpu;
  const colorClass = AGENT_COLORS[type] || AGENT_COLORS.technical;

  return (
    <div
      className={cn(
        "inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium transition-all",
        colorClass,
        isActive && "ring-1 ring-white/20"
      )}
    >
      {isActive ? (
        <Loader2 className="h-3 w-3 animate-spin" />
      ) : (
        <Icon className="h-3 w-3" />
      )}
      <span>{AGENT_LABELS[type] || agentName}</span>
      {taskType && (
        <span className="opacity-60">· {taskType}</span>
      )}
      {isReranking && (
        <span className="text-[10px] px-1 rounded bg-white/10">Rerank</span>
      )}
    </div>
  );
}

interface AgentCardProps {
  agentName: AgentType;
  isActive: boolean;
  onClick?: () => void;
}

export function AgentCard({ agentName, isActive, onClick }: AgentCardProps) {
  const Icon = AGENT_ICONS[agentName] || Cpu;

  return (
    <button
      onClick={onClick}
      className={cn(
        "w-full text-left p-3 rounded-lg border transition-all hover:bg-secondary/50",
        isActive
          ? "border-primary/30 bg-secondary"
          : "border-transparent"
      )}
    >
      <div className="flex items-center gap-2 text-sm">
        <Icon className="h-4 w-4 text-muted-foreground" />
        <span className="font-medium">{AGENT_LABELS[agentName]}</span>
      </div>
      <p className="text-xs text-muted-foreground mt-1">
        {AGENT_DESCRIPTIONS[agentName]}
      </p>
    </button>
  );
}
