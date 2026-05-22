"use client";

import { useState, useRef, useCallback, KeyboardEvent } from "react";
import { Send, Square, Paperclip, X, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";
import type { UploadedFile } from "@/types";

interface ChatInputProps {
  onSend: (query: string) => void;
  onStop: () => void;
  isStreaming: boolean;
  selectedFile: UploadedFile | null;
  onClearFile: () => void;
  disabled?: boolean;
}

export function ChatInput({
  onSend,
  onStop,
  isStreaming,
  selectedFile,
  onClearFile,
  disabled,
}: ChatInputProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleSend = useCallback(() => {
    const trimmed = value.trim();
    if (!trimmed || isStreaming || disabled) return;
    onSend(trimmed);
    setValue("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  }, [value, isStreaming, disabled, onSend]);

  const handleKeyDown = useCallback(
    (e: KeyboardEvent<HTMLTextAreaElement>) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        handleSend();
      }
    },
    [handleSend]
  );

  const handleInput = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  }, []);

  return (
    <div className="border-t border-border bg-background/80 backdrop-blur-sm">
      {/* Selected file indicator */}
      {selectedFile && (
        <div className="flex items-center gap-2 px-4 pt-2 text-xs text-muted-foreground">
          <Paperclip className="h-3 w-3" />
          <span className="font-medium text-foreground">{selectedFile.name}</span>
          <button
            onClick={onClearFile}
            className="hover:text-foreground p-0.5"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      )}

      <div className="flex items-end gap-2 p-3">
        <textarea
          ref={textareaRef}
          value={value}
          onChange={(e) => {
            setValue(e.target.value);
            handleInput();
          }}
          onKeyDown={handleKeyDown}
          placeholder={
            selectedFile
              ? "Ask a question about this file..."
              : "Upload a file to get started..."
          }
          rows={1}
          disabled={isStreaming}
          className={cn(
            "flex-1 resize-none bg-secondary/50 rounded-xl px-4 py-2.5 text-sm",
            "placeholder:text-muted-foreground/50",
            "focus:outline-none focus:ring-2 focus:ring-primary/20",
            "disabled:opacity-50",
            "max-h-[200px]"
          )}
        />

        {isStreaming ? (
          <button
            onClick={onStop}
            className="flex-shrink-0 h-9 w-9 rounded-xl bg-red-500/10 text-red-400 hover:bg-red-500/20 flex items-center justify-center transition-colors"
          >
            <Square className="h-4 w-4" />
          </button>
        ) : (
          <button
            onClick={handleSend}
            disabled={!value.trim() || disabled}
            className={cn(
              "flex-shrink-0 h-9 w-9 rounded-xl flex items-center justify-center transition-all",
              value.trim() && !disabled
                ? "bg-primary text-primary-foreground hover:opacity-90"
                : "bg-secondary text-muted-foreground cursor-not-allowed"
            )}
          >
            {disabled ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        )}
      </div>
    </div>
  );
}
