/**
 * AION API Edition — Standalone API Client
 * Zero local-model / Ollama / Orval / workspace dependencies.
 */

export function initAPI() {
  console.log("[AION API Edition] Connected via /api proxy");
}

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.error ?? `HTTP ${res.status}`);
  }
  return res.json();
}

async function post<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: res.statusText }));
    throw new Error(err.error ?? `HTTP ${res.status}`);
  }
  return res.json();
}

export const aionAPI = {
  health: () => get<{ status: string; mode: string; provider: string; model: string; has_api_key: boolean }>("/api/health"),

  upload: async (file: File, subject?: string, category?: string) => {
    const form = new FormData();
    form.append("file", file);
    if (subject) form.append("subject", subject);
    if (category) form.append("category", category);
    const res = await fetch("/api/upload", { method: "POST", body: form });
    if (!res.ok) throw new Error(`Upload failed: ${res.statusText}`);
    return res.json() as Promise<{ document_id: string; id: string; filename: string }>;
  },

  generate: (payload: {
    document_id?: string;
    file_id?: string;
    department?: string;
    subject?: string;
    subject_code?: string;
    semester?: string;
    exam_type?: string;
    scheme_id?: string;
    marks_split?: number[][];
    include_visuals?: boolean;
    courseOutcomes?: string[];
  }) =>
    post<{
      success: boolean;
      paper_id: string;
      paper_status: string;
      export_eligible: boolean;
      paper: any;
      qa_report: any;
      telemetry: any;
      error?: string;
    }>("/api/generate", payload),

  regenerateSlot: (payload: { paper_id: string; slot_id?: string; question_number?: number }) =>
    post<{
      success: boolean;
      paper_id: string;
      paper_status: string;
      paper: any;
      qa_report: any;
      error?: string;
    }>("/api/regenerate-slot", payload),

  downloadPdf: async (paper: any): Promise<Blob> => {
    const res = await fetch("/api/download/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(paper),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error ?? `PDF export failed (HTTP ${res.status})`);
    }
    return res.blob();
  },

  exportDocx: async (paper: any): Promise<Blob> => {
    const res = await fetch("/api/export/docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(paper),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error ?? `DOCX export failed (HTTP ${res.status})`);
    }
    return res.blob();
  },
};
