import { afterEach, describe, expect, it, vi } from 'vitest';
import { continueAnalysis, getProgress, getResults, listPapers, startAnalysis, uploadAndStartAnalysis, uploadPapers } from './apiClient';

const backendPaper = {
  paper_id: 'paper-123',
  filename: 'study.pdf',
  total_pages: 12,
  pages_with_text: 12,
  total_chunks: 24,
  status: 'processed',
};

class MockXmlHttpRequest {
  static responses = [];
  static requests = [];

  constructor() {
    this.upload = {};
    this.timeout = 0;
  }

  open(method, url) {
    this.method = method;
    this.url = url;
  }

  send(form) {
    this.form = form;
    MockXmlHttpRequest.requests.push(this);
    this.upload.onprogress?.({ lengthComputable: true, loaded: 100, total: 100 });
    const response = MockXmlHttpRequest.responses.shift();
    if (response.type === 'network-error') {
      this.onerror?.();
      return;
    }
    this.status = response.status;
    this.responseText = JSON.stringify(response.body);
    this.onload?.();
  }
}

function pdf(name, size = 100) {
  const file = new File(['pdf'], name, { type: 'application/pdf' });
  Object.defineProperty(file, 'size', { value: size });
  return file;
}

describe('paper API client', () => {
  afterEach(() => {
    vi.restoreAllMocks();
    MockXmlHttpRequest.responses = [];
    MockXmlHttpRequest.requests = [];
    globalThis.XMLHttpRequest = undefined;
  });

  it('lists and normalizes persisted papers for the library', async () => {
    globalThis.window = globalThis;
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      headers: new Headers({ 'content-type': 'application/json' }),
      json: async () => ({ total: 1, papers: [{ ...backendPaper, original_filename: 'study.pdf', metadata: { title: 'Study title' } }] }),
    });

    const { papers, total } = await listPapers();

    expect(globalThis.fetch).toHaveBeenCalledWith('http://127.0.0.1:8000/api/papers?skip=0&limit=100', expect.any(Object));
    expect(total).toBe(1);
    expect(papers).toEqual([expect.objectContaining({
      id: 'paper-123', filename: 'study.pdf', title: 'Study title', pages: 12, provenance: 'unknown',
    })]);
  });

  it('uploads one PDF to the confirmed endpoint and field name', async () => {
    globalThis.XMLHttpRequest = MockXmlHttpRequest;
    MockXmlHttpRequest.responses = [{ status: 201, body: backendPaper }];

    const result = await uploadPapers([pdf('study.pdf')]);

    expect(result.failures).toEqual([]);
    expect(result.papers).toEqual([expect.objectContaining({ id: 'paper-123', filename: 'study.pdf', pages: 12 })]);
    expect(MockXmlHttpRequest.requests[0].method).toBe('POST');
    expect(MockXmlHttpRequest.requests[0].url).toBe('http://127.0.0.1:8000/api/papers/upload');
    expect(MockXmlHttpRequest.requests[0].form.get('file').name).toBe('study.pdf');
    expect(MockXmlHttpRequest.requests[0].form.get('files')).toBeNull();
  });

  it('uploads multiple selected PDFs individually and reports aggregate progress', async () => {
    globalThis.XMLHttpRequest = MockXmlHttpRequest;
    MockXmlHttpRequest.responses = [
      { status: 201, body: backendPaper },
      { status: 201, body: { ...backendPaper, paper_id: 'paper-456', filename: 'second.pdf' } },
    ];
    const progress = vi.fn();

    const result = await uploadPapers([pdf('study.pdf'), pdf('second.pdf')], progress);

    expect(MockXmlHttpRequest.requests).toHaveLength(2);
    expect(MockXmlHttpRequest.requests.every((request) => request.url.endsWith('/api/papers/upload'))).toBe(true);
    expect(result.papers.map((paper) => paper.id)).toEqual(['paper-123', 'paper-456']);
    expect(progress).toHaveBeenLastCalledWith(100);
  });

  it('returns a meaningful backend validation error without discarding other results', async () => {
    globalThis.XMLHttpRequest = MockXmlHttpRequest;
    MockXmlHttpRequest.responses = [
      { status: 201, body: backendPaper },
      { status: 422, body: { detail: 'No readable text was found.' } },
    ];

    const result = await uploadPapers([pdf('study.pdf'), pdf('scan.pdf')]);

    expect(result.papers).toHaveLength(1);
    expect(result.failures).toEqual([expect.objectContaining({ filename: 'scan.pdf', error: expect.objectContaining({ message: 'No readable text was found.', status: 422 }) })]);
  });
});

describe('Phase 9 analysis API', () => {
  afterEach(() => vi.unstubAllGlobals());
  const run = { run_id: 'analysis:local-fixture', status: 'queued' };
  const respond = (body, status = 200, headers = {}) => Promise.resolve(new Response(JSON.stringify(body), {
    status, headers: { 'content-type': 'application/json', ...headers },
  }));

  it('submits reviewed paper IDs and the run options to the asynchronous start route', async () => {
    const fetcher = vi.fn(() => respond(run, 202));
    vi.stubGlobal('fetch', fetcher);
    const request = { paper_ids: ['paper-123'], question: 'Sampling comparability', provenance_mode: 'genuine',
      include_critic: false, max_assessments: 1 };
    await expect(startAnalysis(request)).resolves.toEqual(run);
    const [url, options] = fetcher.mock.calls[0];
    expect(url).toMatch(/\/api\/analysis$/);
    expect(options.method).toBe('POST');
    expect(JSON.parse(options.body)).toEqual(request);
  });

  it('uploads one PDF, with options in the query and no implicit genuine classification', async () => {
    const fetcher = vi.fn(() => respond({ ...run, status: 'awaiting_provenance' }, 202));
    vi.stubGlobal('fetch', fetcher);
    await expect(uploadAndStartAnalysis(pdf('new.pdf'), { provenance_mode: 'synthetic', include_critic: false }))
      .resolves.toMatchObject({ status: 'awaiting_provenance' });
    const [url, options] = fetcher.mock.calls[0];
    expect(new URL(url).pathname).toBe('/api/analysis/upload');
    expect(new URL(url).searchParams.get('provenance_mode')).toBe('synthetic');
    expect(options.body.get('file').name).toBe('new.pdf');
  });

  it('retrieves progress and results, and preserves the quota retry response', async () => {
    const fetcher = vi.fn(() => respond(run)).mockImplementationOnce(() => respond(run))
      .mockImplementationOnce(() => respond({ run, candidates: [], warnings: [] }))
      .mockImplementationOnce(() => respond({ detail: { code: 'rate_limited' } }, 429, { 'retry-after': '45' }));
    vi.stubGlobal('fetch', fetcher);
    await getProgress(run.run_id);
    await getResults(run.run_id);
    await expect(continueAnalysis(run.run_id)).rejects.toMatchObject({ status: 429, retryAfter: 45 });
    expect(fetcher.mock.calls.map(([url]) => new URL(url).pathname)).toEqual([
      '/api/analysis/analysis%3Alocal-fixture', '/api/analysis/analysis%3Alocal-fixture/results',
      '/api/analysis/analysis%3Alocal-fixture/continue',
    ]);
    expect(fetcher.mock.calls[2][1].method).toBe('POST');
  });
});
