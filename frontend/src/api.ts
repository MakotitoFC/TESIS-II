const defaultApiUrl = import.meta.env.DEV ? 'http://127.0.0.1:8000' : '';
export const API_BASE = (import.meta.env.VITE_API_URL || defaultApiUrl).replace(/\/$/, '');

export async function apiFetch<T = any>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }
  if (!res.ok) {
    const msg = typeof data?.detail === 'string' ? data.detail : `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return data as T;
}

export async function apiJson<T = any>(path: string, method: string, body?: unknown): Promise<T> {
  return apiFetch<T>(path, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
}

export function recordUiAudit(
  action: string,
  module: string,
  summary: string,
  details: Record<string, unknown> = {},
  actor = 'usuario'
): void {
  fetch(`${API_BASE}/api/audit`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, module, actor, status: 'ok', summary, details }),
  }).catch(() => {});
}

export function subscribeJobEvents(
  jobId: string,
  onLine: (line: string) => void,
  onEnd: (status: string) => void
): () => void {
  const es = new EventSource(`${API_BASE}/jobs/${jobId}/events`);
  es.onmessage = (e) => onLine(e.data);
  es.addEventListener('end', (e: MessageEvent) => {
    es.close();
    onEnd(e.data);
  });
  es.onerror = () => {
    es.close();
    onEnd('disconnected');
  };
  return () => es.close();
}
