"use client";

import { useCallback, useRef, useState } from "react";
import { Upload, X, FileText, Loader2 } from "lucide-react";
import { cn, formatFileSize } from "@/lib/utils";
import { useFileUpload } from "@/hooks/use-file-upload";
import type { UploadedFile } from "@/types";

interface FileUploadProps {
  onFileSelect: (file: UploadedFile) => void;
  selectedFile: UploadedFile | null;
}

export function FileUpload({ onFileSelect, selectedFile }: FileUploadProps) {
  const { files, uploading, uploadProgress, upload, removeFile } =
    useFileUpload();
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragOver(false);
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [upload],
  );

  const handleFile = async (file: File) => {
    const validTypes = [".pdf", ".md", ".markdown", ".txt"];
    const ext = "." + file.name.split(".").pop()?.toLowerCase();
    if (!validTypes.includes(ext)) {
      alert(`Unsupported file type: ${ext}. Supported: PDF, MD, TXT`);
      return;
    }
    await upload(file);
  };

  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={cn(
          "border-2 border-dashed rounded-lg p-6 text-center cursor-pointer transition-all",
          dragOver
            ? "border-primary/50 bg-primary/5"
            : "border-border hover:border-muted-foreground/30 hover:bg-secondary/50"
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,.md,.markdown,.txt"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleFile(f);
          }}
        />
        {uploading ? (
          <div className="flex flex-col items-center gap-2">
            <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
            <span className="text-sm text-muted-foreground">{uploadProgress}</span>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-2">
            <Upload className="h-6 w-6 text-muted-foreground" />
            <span className="text-sm text-muted-foreground">
              Drop PDF/MD/TXT or click to upload
            </span>
          </div>
        )}
      </div>

      {files.length > 0 && (
        <div className="space-y-1">
          {files.map((f) => (
            <div
              key={f.name}
              onClick={() => onFileSelect(f)}
              className={cn(
                "flex items-center justify-between px-3 py-2 rounded-md text-xs cursor-pointer transition-colors",
                selectedFile?.name === f.name
                  ? "bg-primary/10 text-primary border border-primary/20"
                  : "bg-secondary/50 hover:bg-secondary text-muted-foreground"
              )}
            >
              <div className="flex items-center gap-2">
                <FileText className="h-3.5 w-3.5" />
                <span className="font-medium">{f.name}</span>
                <span className="opacity-50">{formatFileSize(f.size)}</span>
              </div>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  removeFile(f.name);
                  if (selectedFile?.name === f.name) onFileSelect(null as unknown as UploadedFile);
                }}
                className="hover:text-foreground p-0.5"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
