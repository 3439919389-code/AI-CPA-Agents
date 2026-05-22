import type { WorkflowRequest, WorkflowResult } from "@/types";

const API_BASE = "/api";

export async function uploadFile(file: File): Promise<{
  status: string;
  filename?: string;
  chunks?: number;
  message?: string;
}> {
  const formData = new FormData();
  formData.append("file", file);

  const ext = file.name.split(".").pop()?.toLowerCase();
  const endpoint = ext === "pdf"
    ? `${API_BASE}/ingest/pdf`
    : `${API_BASE}/ingest/text`;

  if (endpoint.includes("text")) {
    const text = await file.text();
    return fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, source: file.name }),
    }).then((r) => r.json());
  }

  return fetch(endpoint, {
    method: "POST",
    body: formData,
  }).then((r) => r.json());
}

export async function runWorkflow(
  req: WorkflowRequest,
): Promise<WorkflowResult> {
  const res = await fetch(`${API_BASE}/workflow/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export function streamWorkflow(
  req: WorkflowRequest,
  onStatus: (stage: string, message: string) => void,
  onToken: (token: string) => void,
  onDone: (result: WorkflowResult) => void,
  onError: (message: string) => void,
): AbortController {
  const controller = new AbortController();

  fetch(`${API_BASE}/workflow/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
    signal: controller.signal,
  })
    .then(async (res) => {
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      const reader = res.body?.getReader();
      if (!reader) throw new Error("No response body");

      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const data = line.slice(6);
          if (data === "[DONE]") return;

          try {
            const event = JSON.parse(data);
            if (!event.type && !event.event) continue;
            handleSSEEvent(event, onStatus, onToken, onDone, onError);
          } catch {
            // ignore parse errors
          }
        }
      }
    })
    .catch((err) => {
      if (err.name !== "AbortError") {
        onError(err.message);
      }
    });

  return controller;
}

// Parse the full SSE stream properly
export function createSSEReader(
  onStatus: (stage: string, message: string) => void,
  onToken: (token: string) => void,
  onDone: (result: WorkflowResult) => void,
  onError: (message: string) => void,
): (chunk: string) => void {
  let currentEvent = "";

  return (chunk: string) => {
    const lines = chunk.split("\n");
    let dataContent = "";

    for (const line of lines) {
      if (line.startsWith("event: ")) {
        currentEvent = line.slice(7).trim();
      } else if (line.startsWith("data: ")) {
        dataContent = line.slice(6).trim();
        if (dataContent === "[DONE]") return;

        try {
          const parsed = JSON.parse(dataContent);
          handleSSEEvent(
            { event: currentEvent, ...parsed },
            onStatus,
            onToken,
            onDone,
            onError,
          );
        } catch {
          // skip
        }
      }
    }
  };
}

function handleSSEEvent(
  data: Record<string, unknown>,
  onStatus: (stage: string, message: string) => void,
  onToken: (token: string) => void,
  onDone: (result: WorkflowResult) => void,
  onError: (message: string) => void,
) {
  const type = (data.event as string) || (data.type as string);

  if (type === "status" && data.stage && data.message) {
    onStatus(data.stage as string, data.message as string);
  } else if (type === "token" && data.content) {
    onToken(data.content as string);
  } else if (type === "done" && data.result) {
    onDone(data.result as WorkflowResult);
  } else if (type === "error") {
    onError((data.message as string) || "Unknown error");
  }
}
