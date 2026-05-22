export interface SourceDoc {
  text: string;
  score: number;
  rerank_score?: number | null;
  metadata?: Record<string, unknown>;
}

export interface WorkflowTrace {
  total_seconds: number;
  status: string;
}

export interface WorkflowResult {
  answer: string;
  sources: SourceDoc[];
  task_type: string;
  agent_name: string;
  method: string;
  chunk_count: number;
  status: string;
  trace: WorkflowTrace;
}

export interface WorkflowRequest {
  file_path: string;
  query: string;
}

export type WorkflowStage =
  | "parsing"
  | "chunking"
  | "embedding"
  | "searching"
  | "reranking"
  | "generating"
  | "done";

export interface StageEvent {
  stage: WorkflowStage;
  message: string;
}

export interface TokenEvent {
  content: string;
}

export interface SSEEvent {
  type: "status" | "token" | "done" | "error";
  stage?: WorkflowStage;
  message?: string;
  content?: string;
  result?: WorkflowResult;
  error?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: number;
  sources?: SourceDoc[];
  agent_name?: string;
  task_type?: string;
  method?: string;
  trace?: WorkflowTrace;
}

export interface UploadedFile {
  name: string;
  path: string;
  size: number;
  uploadedAt: number;
}

export type AgentType = "technical" | "report" | "swot" | "market";

export const AGENT_LABELS: Record<AgentType, string> = {
  technical: "Technical QA",
  report: "Report",
  swot: "SWOT",
  market: "Market",
};

export const AGENT_DESCRIPTIONS: Record<AgentType, string> = {
  technical: "技术文档 QA / 精准回答",
  report: "长报告生成 / Markdown 章节",
  swot: "SWOT 分析 / 风险评估",
  market: "市场调研 / 竞品分析",
};
