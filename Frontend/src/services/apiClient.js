import { API_CONFIG, apiUrl } from '../config/api';

export class ApiError extends Error {
  constructor(message, status, details, retryAfter = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
    this.retryAfter = retryAfter;
  }
}

export function messageFromPayload(payload, fallback) {
  if (typeof payload?.detail === 'string') return payload.detail;
  if (typeof payload?.detail?.message === 'string') return payload.detail.message;
  if (Array.isArray(payload?.detail)) return payload.detail.map(({ msg }) => msg).filter(Boolean).join(' ') || fallback;
  const conflicts = {
    provenance_review_required: 'A paper is awaiting provenance review.',
    provenance_mismatch: 'Choose papers with provenance that matches this analysis.',
    paper_not_ready: 'A selected paper is still processing.',
    analysis_already_running: 'This analysis is already running. Check its progress.',
    analysis_finished: 'This analysis has already finished.',
    rate_limited: 'The provider quota is still cooling down.',
  };
  if (typeof payload?.detail?.code === 'string') return conflicts[payload.detail.code] || fallback;
  if (typeof payload?.message === 'string') return payload.message;
  return fallback;
}

export function normalisePaper(paper) {
  const metadata = paper.metadata || {};
  return {
    ...paper,
    id: paper.id || paper.paper_id,
    paper_id: paper.paper_id || paper.id,
    filename: paper.filename || paper.original_filename,
    title: paper.title || metadata.title,
    authors: paper.authors || (metadata.author ? [metadata.author] : undefined),
    pages: paper.pages || paper.total_pages,
    provenance: paper.provenance || 'unknown',
  };
}

async function request(path, { signal, url = apiUrl(path), ...options } = {}) {
  const controller = new AbortController();
  const stop = () => controller.abort();
  if (signal?.aborted) stop();
  signal?.addEventListener('abort', stop, { once: true });
  const timer = setTimeout(stop, API_CONFIG.timeoutMs);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    const type = response.headers.get('content-type') || '';
    const payload = type.includes('application/json') ? await response.json() : await response.text();
    if (!response.ok) {
      const retry = response.headers.get('retry-after');
      throw new ApiError(messageFromPayload(payload, `Request failed (${response.status}).`),
        response.status, payload, /^\d+$/.test(retry || '') ? Number(retry) : null);
    }
    return payload;
  } catch (error) {
    if (signal?.aborted) throw error;
    if (error.name === 'AbortError') throw new ApiError('The request timed out. Check that the API is running and try again.');
    if (error instanceof ApiError) throw error;
    throw new ApiError('Could not reach the API. Confirm the backend URL and its CORS settings.');
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', stop);
  }
}

function authRequest(action, options) {
  const path = `/api/auth/${action}`;
  const url = new URL(apiUrl(path), window.location.origin);
  // Cookies require the same site, including a matching loopback hostname.
  const loopback = ['localhost', '127.0.0.1'];
  if (loopback.includes(url.hostname) && loopback.includes(window.location.hostname)) {
    url.hostname = window.location.hostname;
  }
  return request(path, { ...options, url: url.href, credentials: 'include', redirect: 'error' });
}

export const getSession = (signal) => authRequest('session', { signal });
export const signIn = (email, password) => authRequest('login', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ email, password }),
});
export const signOut = () => authRequest('logout', { method: 'POST' });

export async function listPapers({ skip = 0, signal } = {}) {
  const params = new URLSearchParams({ skip, limit: 100 });
  const payload = await request(`${API_CONFIG.endpoints.papers}?${params}`, { signal });
  return { ...payload, papers: payload.papers.map(normalisePaper) };
}

function uploadOnePaper(file, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', file);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', apiUrl(API_CONFIG.endpoints.paperUpload));
    xhr.timeout = API_CONFIG.timeoutMs;
    xhr.upload.onprogress = (event) => { if (event.lengthComputable) onProgress?.(Math.round((event.loaded / event.total) * 100)); };
    xhr.onerror = () => reject(new ApiError('Could not reach the API. Confirm the backend URL and its CORS settings.'));
    xhr.ontimeout = () => reject(new ApiError('The upload timed out. Please try again.'));
    xhr.onload = () => {
      let payload = {};
      try { payload = xhr.responseText ? JSON.parse(xhr.responseText) : {}; } catch { /* backend returned non-JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) resolve(normalisePaper(payload));
      else reject(new ApiError(messageFromPayload(payload, `Upload failed (${xhr.status}).`), xhr.status, payload));
    };
    xhr.send(form);
  });
}

/**
 * The FastAPI API accepts one `file` at a time. Selected files are therefore
 * uploaded individually, retaining progress while allowing successful papers
 * to appear even if another file fails validation.
 */
export async function uploadPapers(files, onProgress, onPaperUploaded) {
  const queue = [...files];
  const totalBytes = queue.reduce((total, file) => total + (file.size || 0), 0);
  let completedBytes = 0;
  const papers = [];
  const failures = [];

  for (const file of queue) {
    try {
      const paper = await uploadOnePaper(file, (fileProgress) => {
        const uploadedBytes = totalBytes ? ((file.size || 0) * fileProgress) / 100 : 0;
        const progress = totalBytes ? Math.round(((completedBytes + uploadedBytes) / totalBytes) * 100) : 0;
        onProgress?.(progress);
      });
      completedBytes += file.size || 0;
      papers.push(paper);
      onPaperUploaded?.(paper);
      onProgress?.(totalBytes ? Math.round((completedBytes / totalBytes) * 100) : 100);
    } catch (error) {
      completedBytes += file.size || 0;
      failures.push({ filename: file.name, error: error instanceof ApiError ? error : new ApiError('The upload failed unexpectedly.') });
      onProgress?.(totalBytes ? Math.round((completedBytes / totalBytes) * 100) : 100);
    }
  }
  return { papers, failures };
}

export const startAnalysis = (input) => request(API_CONFIG.endpoints.analysis, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(input),
});

export function uploadAndStartAnalysis(file, options) {
  const form = new FormData();
  form.append('file', file);
  const params = new URLSearchParams(Object.entries(options).filter(([, value]) => value != null));
  return request(`${API_CONFIG.endpoints.analysisUpload}?${params}`, { method: 'POST', body: form });
}

const runPath = (id) => `${API_CONFIG.endpoints.analysis}/${encodeURIComponent(id)}`;
export const getProgress = (id, signal) => request(runPath(id), { signal });
export const getResults = (id, signal) => request(`${runPath(id)}/results`, { signal });
export const continueAnalysis = (id) => request(`${runPath(id)}/continue`, { method: 'POST' });
