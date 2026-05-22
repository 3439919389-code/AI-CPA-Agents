"use client";

import { useState, useCallback } from "react";
import { uploadFile as apiUpload } from "@/lib/api";
import type { UploadedFile } from "@/types";

export function useFileUpload() {
  const [files, setFiles] = useState<UploadedFile[]>([]);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState("");

  const upload = useCallback(async (file: File) => {
    setUploading(true);
    setUploadProgress(`Uploading ${file.name}...`);

    try {
      const result = await apiUpload(file);
      if (result.status === "ok") {
        const uploaded: UploadedFile = {
          name: file.name,
          path: file.name,
          size: file.size,
          uploadedAt: Date.now(),
        };
        setFiles((prev) => {
          const existing = prev.filter((f) => f.name !== file.name);
          return [...existing, uploaded];
        });
        setUploadProgress(`Done: ${result.chunks || 0} chunks`);
      } else {
        setUploadProgress(`Failed: ${result.message}`);
      }
    } catch (e) {
      setUploadProgress(`Error: ${(e as Error).message}`);
    } finally {
      setUploading(false);
    }
  }, []);

  const removeFile = useCallback((name: string) => {
    setFiles((prev) => prev.filter((f) => f.name !== name));
  }, []);

  return { files, uploading, uploadProgress, upload, removeFile };
}
