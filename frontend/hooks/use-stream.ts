"use client";

import { useCallback, useRef, useState } from "react";
import type { WorkflowResult, WorkflowStage } from "@/types";

interface StreamState {
  isStreaming: boolean;
  statusMessage: string;
  currentStage: WorkflowStage | "";
  tokens: string;
  result: WorkflowResult | null;
  error: string | null;
}

export function useStream() {
  const [state, setState] = useState<StreamState>({
    isStreaming: false,
    statusMessage: "",
    currentStage: "",
    tokens: "",
    result: null,
    error: null,
  });
  const controllerRef = useRef<AbortController | null>(null);

  const start = useCallback((filePath: string, query: string) => {
    setState({
      isStreaming: true,
      statusMessage: "Connecting...",
      currentStage: "",
      tokens: "",
      result: null,
      error: null,
    });

    const controller = new AbortController();
    controllerRef.current = controller;

    let eventType = "";
    let accumulatedTokens = "";

    fetch("/api/workflow/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ file_path: filePath, query }),
      signal: controller.signal,
    })
      .then(async (res) => {
        if (!res.ok) {
          const text = await res.text().catch(() => "");
          throw new Error(`HTTP ${res.status}${text ? `: ${text}` : ""}`);
        }
        const reader = res.body?.getReader();
        if (!reader) throw new Error("No stream body");

        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });

          while (buffer.includes("\n")) {
            const nl = buffer.indexOf("\n");
            const line = buffer.slice(0, nl).trim();
            buffer = buffer.slice(nl + 1);

            if (line.startsWith("event: ")) {
              eventType = line.slice(7);
            } else if (line.startsWith("data: ")) {
              const data = line.slice(6);
              if (data === "[DONE]") return;

              try {
                const parsed = JSON.parse(data);
                const type = eventType || parsed.type;

                if (type === "status" && parsed.stage) {
                  setState((s) => ({
                    ...s,
                    currentStage: parsed.stage as WorkflowStage,
                    statusMessage: parsed.message || "",
                  }));
                } else if (type === "token" && parsed.content) {
                  accumulatedTokens += parsed.content;
                  setState((s) => ({
                    ...s,
                    tokens: accumulatedTokens,
                    statusMessage: "",
                  }));
                } else if (type === "done") {
                  const result = parsed as WorkflowResult;
                  setState((s) => ({
                    ...s,
                    isStreaming: false,
                    tokens: result.answer || accumulatedTokens,
                    result,
                    currentStage: "done",
                    statusMessage: "",
                  }));
                } else if (type === "error") {
                  setState((s) => ({
                    ...s,
                    isStreaming: false,
                    error: parsed.message || parsed.error || "Unknown error",
                  }));
                }
              } catch {
                // skip parse errors
              }
              eventType = "";
            }
          }
        }
      })
      .catch((err) => {
        if (err.name !== "AbortError") {
          setState((s) => ({
            ...s,
            isStreaming: false,
            error: err.message,
          }));
        }
      });
  }, []);

  const stop = useCallback(() => {
    controllerRef.current?.abort();
    setState((s) => ({ ...s, isStreaming: false }));
  }, []);

  return { ...state, start, stop };
}
