"use client";

import { MessageSquarePlus, Settings, Cpu, Trash2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { FileUpload } from "./file-upload";
import type { UploadedFile } from "@/types";

interface SidebarProps {
  selectedFile: UploadedFile | null;
  onFileSelect: (file: UploadedFile) => void;
  onNewChat: () => void;
  chatCount: number;
}

export function Sidebar({
  selectedFile,
  onFileSelect,
  onNewChat,
  chatCount,
}: SidebarProps) {
  return (
    <div className="w-72 flex-shrink-0 border-r border-border bg-card flex flex-col h-full">
      {/* Header */}
      <div className="px-4 py-4 border-b border-border">
        <div className="flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-lg bg-primary/10 flex items-center justify-center">
            <Cpu className="h-4 w-4 text-primary" />
          </div>
          <div>
            <h1 className="text-sm font-semibold tracking-tight">CPA Agents</h1>
            <p className="text-[10px] text-muted-foreground">v0.2.0</p>
          </div>
        </div>
      </div>

      {/* New Chat */}
      <div className="px-3 py-3 border-b border-border">
        <button
          onClick={onNewChat}
          className="w-full flex items-center gap-2 px-3 py-2 rounded-lg border border-border hover:bg-secondary/50 text-sm transition-colors"
        >
          <MessageSquarePlus className="h-4 w-4 text-muted-foreground" />
          <span>New Chat</span>
          {chatCount > 0 && (
            <span className="ml-auto text-[10px] text-muted-foreground">
              {chatCount}
            </span>
          )}
        </button>
      </div>

      {/* Chat history placeholder */}
      {chatCount > 0 && (
        <div className="px-3 py-2 border-b border-border">
          <p className="text-[10px] font-semibold text-muted-foreground uppercase tracking-wider px-2 py-1">
            Recent Chats
          </p>
          <div className="space-y-0.5">
            {Array.from({ length: Math.min(chatCount, 5) }).map((_, i) => (
              <div
                key={i}
                className="flex items-center gap-2 px-2 py-1.5 rounded text-xs text-muted-foreground hover:bg-secondary/50 cursor-pointer transition-colors"
              >
                <MessageSquarePlus className="h-3 w-3 opacity-50" />
                <span className="truncate flex-1">Chat {chatCount - i}</span>
                <Trash2 className="h-3 w-3 opacity-0 hover:opacity-50 transition-opacity" />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* File Upload */}
      <div className="px-3 py-3 border-b border-border">
        <p className="text-[10px] font-semibold text-muted-foreground uppercase tracking-wider px-2 py-1">
          Document
        </p>
        <FileUpload onFileSelect={onFileSelect} selectedFile={selectedFile} />
      </div>

      {/* Spacer */}
      <div className="flex-1" />

      {/* Footer */}
      <div className="px-3 py-3 border-t border-border">
        <button className="w-full flex items-center gap-2 px-2 py-1.5 rounded text-xs text-muted-foreground hover:bg-secondary/50 transition-colors">
          <Settings className="h-3.5 w-3.5" />
          <span>Settings</span>
        </button>
      </div>
    </div>
  );
}
