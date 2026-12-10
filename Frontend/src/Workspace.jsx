import { useEffect, useId, useRef, useState } from 'react';
import { explain, isActiveRun, isPdf, label, MAX_SELECTED_PAPERS, paperSelectionIssue, paperTitle, STAGES } from './analysisState';

const statusTitles = {
  processed: 'Processed',
  unknown: 'Needs review',
  awaiting_provenance: 'Awaiting review',
  deferred: 'Deferred',
  empty: 'No findings',
  missing: 'Not assessed',
};

export function Status({ value }) {
  const tone = ['genuine', 'processed', 'completed', 'supported', 'evidence_supported'].includes(value) ? 'good'
    : ['partial', 'paused', 'deferred', 'unknown', 'awaiting_provenance', 'insufficient_evidence', 'requires_revision'].includes(value) ? 'attention'
      : ['failed', 'unavailable', 'rejected', 'refuted'].includes(value) ? 'error'
        : ['queued', 'running', 'processing'].includes(value) ? 'active' : 'neutral';
  return <span className={`status status--${tone}`}>{statusTitles[value] || label(value) || 'Unknown'}</span>;
}

export function Notice({ kind = 'normal', children }) {
  return <div className={`notice notice--${kind}`} role={kind === 'error' ? 'alert' : 'status'}>{children}</div>;
}

export function PageHeading({ title, children, actions }) {
  return <header className="page-heading">
    <div><h1>{title}</h1>{children && <p>{children}</p>}</div>
    {actions && <div className="page-actions">{actions}</div>}
  </header>;
}

function FilesButton({ label: text, disabled, multiple = false, onFiles, secondary = false }) {
  const input = useRef(null);
  return <>
    <button type="button" className={secondary ? 'button button--secondary' : 'button button--primary'}
      disabled={disabled} onClick={() => input.current.click()}>{text}</button>
    <input ref={input} type="file" accept="application/pdf,.pdf" multiple={multiple} hidden
      onChange={(event) => {
        const files = [...event.currentTarget.files];
        event.currentTarget.value = '';
        if (files.length) onFiles(files);
      }} />
  </>;
}

function ScopeField({ mode, onMode, id }) {
  return <label className="field" htmlFor={id}>
    <span>Evidence scope</span>
    <select id={id} value={mode} onChange={(event) => onMode(event.target.value)}>
      <option value="genuine">Genuine papers</option>
      <option value="synthetic">Synthetic papers</option>
    </select>
  </label>;
}

function SelectedPapers({ selection, remove }) {
  if (!selection.length) return <p className="muted small">Select up to three reviewed papers from the library.</p>;
  return <ul className="selection-list">
    {selection.map((paper) => <li key={paper.id}>
      <div><strong>{paperTitle(paper)}</strong>
        {paper.pages != null && <small>{paper.pages} {paper.pages === 1 ? 'page' : 'pages'}</small>}
      </div>
      <button className="text-button" type="button" aria-label={`Remove ${paperTitle(paper)}`} onClick={() => remove(paper.id, false)}>Remove</button>
    </li>)}
  </ul>;
}

function ProvenanceReview({ papers, onRefresh }) {
  return <div className="review-steps">
    <p>New uploads stay out of analysis until an operator verifies the publication and records its provenance.</p>
    {!!papers?.length && <ul>{papers.map((paper) => <li key={paper.id}>
      <strong>{paperTitle(paper)}</strong>
      {paper.filename && <span>{paper.filename}</span>}
      <code>{paper.id}</code>
    </li>)}</ul>}
    <p>Use the backend’s paper provenance review script with the paper ID and exact filename. Refresh after the operator records the review.</p>
    <button className="button button--secondary" type="button" onClick={onRefresh}>Check review status</button>
  </div>;
}

export function Library({
  papers, total, selection, mode, onMode, onSelectionChange, onAnalysis, loadPapers, loadMore, loading, error, uploading,
  uploadMessage, onUpload,
}) {
  const [search, setSearch] = useState('');
  const [reviewId, setReviewId] = useState('');
  const reviewPanel = useRef(null);
  const selectionPrefix = useId();
  const review = papers.find(({ id }) => id === reviewId);
  const shown = papers.filter((paper) => [
    paperTitle(paper), paper.filename, ...(paper.authors || []), paper.provenance,
  ].some((text) => text?.toLowerCase().includes(search.trim().toLowerCase())));
  useEffect(() => {
    if (reviewId && window.matchMedia('(max-width: 760px)').matches) reviewPanel.current?.focus();
  }, [reviewId]);
  return <>
    <PageHeading title="Paper Library" actions={<>
      <button className="button button--secondary" type="button" onClick={loadPapers} disabled={loading}>Refresh library</button>
      <FilesButton label={uploading ? 'Uploading PDFs…' : 'Upload PDFs'} disabled={uploading} multiple onFiles={onUpload} />
    </>}>Browse your sources and choose papers for analysis.</PageHeading>
    {error && <Notice kind="error">{error}</Notice>}
    {uploadMessage && <Notice kind={uploadMessage.kind}>{uploadMessage.text}</Notice>}
    <div className="workspace-grid">
      <section className="surface catalogue" aria-label="Paper catalogue">
        <div className="mobile-library-tools">
          <ScopeField id="mobile-library-scope" mode={mode} onMode={onMode} />
          {selection.length > 0 && <button type="button" className="button button--primary" onClick={onAnalysis}>
            Analyze {selection.length} {selection.length === 1 ? 'paper' : 'papers'}
          </button>}
        </div>
        <div className="catalogue-tools">
          <label className="search-field"><span className="sr-only">Search papers</span>
            <input type="search" placeholder="Search title, author, or filename" value={search} onChange={(event) => setSearch(event.target.value)} />
          </label>
          <span className="muted small">{search.trim() ? `${shown.length} shown` : `${total} ${total === 1 ? 'paper' : 'papers'}`}</span>
        </div>
        {shown.length ? <table className="paper-table">
          <thead><tr><th scope="col"><span className="sr-only">Select</span></th><th scope="col">Paper</th>
            <th scope="col">Provenance</th><th scope="col">Processing</th><th scope="col">Pages</th></tr></thead>
          <tbody>{shown.map((paper) => {
            const selected = selection.some(({ id }) => id === paper.id);
            const full = selection.length >= MAX_SELECTED_PAPERS && !selected;
            const issue = paperSelectionIssue(paper, mode) || (full ? 'Three papers selected. Remove one to add another.' : '');
            const checkboxId = `${selectionPrefix}-${paper.id}`;
            const issueId = `${checkboxId}-issue`;
            return <tr key={paper.id} className={selected ? 'selected-row' : ''}>
              <td><label className="paper-checkbox">
                <input id={checkboxId} type="checkbox" aria-label={`Select ${paperTitle(paper)}`} checked={selected}
                  disabled={!!issue} aria-describedby={issue ? issueId : undefined}
                  onChange={(event) => onSelectionChange(paper.id, event.currentTarget.checked)} />
              </label></td>
              <th scope="row"><label htmlFor={checkboxId} className={issue ? 'paper-title' : 'paper-title paper-title--selectable'}>
                {paperTitle(paper)}
              </label>
                {paper.authors?.length > 0 && <small>{paper.authors.join(', ')}</small>}
                {paper.filename && paper.title && paper.filename !== paper.title && <small>{paper.filename}</small>}
                <span className="mobile-paper-data"><Status value={paper.provenance} /><Status value={paper.status} />
                  {paper.pages != null && <span className="muted">{paper.pages} pp.</span>}</span>
                {issue && <small id={issueId}>{issue}</small>}
                {paper.provenance === 'unknown' && <button type="button" className="text-button review-link"
                  onClick={() => setReviewId(reviewId === paper.id ? '' : paper.id)} aria-expanded={reviewId === paper.id}
                  aria-controls={reviewId === paper.id ? 'paper-review' : undefined}>Review steps</button>}
              </th>
              <td><Status value={paper.provenance} /></td><td><Status value={paper.status} /></td><td>{paper.pages ?? '—'}</td>
            </tr>;
          })}</tbody>
        </table> : <div className="empty-state">
          <h2>{loading ? 'Loading papers…' : search.trim() ? 'No matching papers' : 'Add a paper to the library'}</h2>
          {!loading && <p>{search.trim() ? 'Try another title, author, or filename.' : 'Upload a text-based PDF to begin provenance review.'}</p>}
        </div>}
        {papers.length < total && <div className="catalogue-footer">
          <span>Search covers the {papers.length} loaded papers.</span>
          <button type="button" className="button button--secondary" disabled={loading} onClick={loadMore}>Load more papers</button>
        </div>}
      </section>
      <aside className="surface side-panel" aria-label="Paper selection">
        <div className="section-title"><h2>Selected papers</h2>
          <span className="count" aria-live="polite">{selection.length} / {MAX_SELECTED_PAPERS}</span></div>
        <ScopeField id="library-scope" mode={mode} onMode={onMode} />
        <SelectedPapers selection={selection} remove={onSelectionChange} />
        <button className="button button--primary" type="button" onClick={onAnalysis} disabled={!selection.length}>Set up analysis</button>
        {review && <div className="panel-section" id="paper-review" ref={reviewPanel} tabIndex={-1}>
          <h3>Provenance review</h3><ProvenanceReview papers={[review]} onRefresh={loadPapers} /></div>}
      </aside>
    </div>
  </>;
}

const limitFields = [
  ['max_chunks_per_paper', 'New chunks per paper', 4],
  ['max_comparisons', 'Comparisons', 4],
  ['max_assessments', 'Assessments per stage', 5],
];

const counts = [
  ['embedded_chunks', 'embedded chunks'], ['processed_chunks', 'processed chunks'],
  ['trusted_claim_sample_count', 'trusted claims in sample'], ['remaining_chunks', 'remaining chunks'],
  ['ranked_count', 'ranked candidates'],
];

function StageUnit({ unit, papers }) {
  const paper = papers.find(({ id }) => id === (unit.details?.paper_id || unit.key));
  const details = counts.filter(([key]) => typeof unit.details?.[key] === 'number')
    .map(([key, text]) => `${unit.details[key]} ${text}`);
  for (const [key, text] of [['gap_ids', 'candidates'], ['eligible_comparison_ids', 'eligible comparisons']]) {
    if (unit.details?.[key]?.length) details.push(`${unit.details[key].length} ${text}`);
  }
  return <li>
    <div><Status value={unit.status} />{paper && <strong>{paperTitle(paper)}</strong>}</div>
    {unit.reason && <p>{explain(unit.reason)}</p>}
    {!!details.length && <small>{details.join(', ')}</small>}
  </li>;
}

function RetryNotice({ seconds }) {
  const [remaining, setRemaining] = useState(seconds);
  useEffect(() => {
    const until = Date.now() + seconds * 1000;
    const update = () => setRemaining(Math.max(0, Math.ceil((until - Date.now()) / 1000)));
    const clock = setInterval(update, 1000);
    update();
    return () => clearInterval(clock);
  }, [seconds]);
  return <p>{remaining ? `Retry available in ${remaining} seconds.` : 'Checking whether continuation is available…'}</p>;
}

function RunProgress({ run, runId, error, papers, action, onRefresh, onContinue, onResults }) {
  const namedStages = new Map(run?.stages?.map((stage) => [stage.stage, stage]) || []);
  const pendingReview = run?.status === 'awaiting_provenance';
  const awaiting = (run?.request?.paper_ids || []).map((id) => papers.find((paper) => paper.id === id) || { id });
  const activeName = STAGES.find(([key]) => key === run?.active_stage)?.[1];
  return <section className="surface progress-panel" aria-labelledby="run-progress">
    <div className="section-title"><h2 id="run-progress">Run progress</h2>{run && <Status value={run.status} />}</div>
    <div className="run-summary">
      {run?.request.question && <strong className="run-name">{run.request.question}</strong>}
      {runId && <code className="run-id">{runId}</code>}
      {!runId && <p>Start an analysis or open a saved run.</p>}
      {runId && !run && !error && <p role="status">Loading run…</p>}
      {run?.reason && <p>{explain(run.reason)}</p>}
      {activeName && <p>{run.status === 'running' ? 'Processing' : 'Current stage'} <strong>{activeName}</strong></p>}
      {run?.retry_after_seconds > 0 && <RetryNotice seconds={run.retry_after_seconds} />}
      {error && <Notice kind="error">{error}</Notice>}
      {pendingReview && <div className="review-summary"><ProvenanceReview papers={awaiting} onRefresh={onRefresh} /></div>}
      <div className="progress-actions">
        {run?.can_continue && <button className="button button--primary" type="button" onClick={onContinue}
          disabled={!!action}>{action === 'continuing' ? 'Continuing…' : run.status === 'partial' ? 'Continue assessments' : 'Continue run'}</button>}
        {run && <button className="button button--secondary" type="button" onClick={onResults}>View results</button>}
        {runId && !pendingReview && <button className="text-button" type="button" onClick={onRefresh}>Check progress</button>}
      </div>
    </div>
    <ol className="stage-list" aria-label="Analysis stages">
      {STAGES.map(([key, title]) => {
        const stage = namedStages.get(key);
        const state = stage?.status || 'pending';
        const expanded = stage?.units?.length > 0;
        const row = <><span className={`stage-mark stage-mark--${state}`} aria-hidden="true" />
          <span>{title}</span><Status value={state} /></>;
        return <li key={key} className={run?.active_stage === key ? 'active-stage' : ''}
          aria-current={run?.active_stage === key ? 'step' : undefined}>
          {expanded ? <details><summary className="stage-row">{row}</summary>
            <ul className="stage-units">{stage.units.map((unit) => <StageUnit key={unit.key} unit={unit} papers={papers} />)}</ul>
          </details> : <div className="stage-row">{row}</div>}
        </li>;
      })}
    </ol>
  </section>;
}

export function Analysis({
  options, setOptions, onMode, selection, onSelectionChange, run, runId, runningError, mutationError, action, onStart, onContinue, onOpen,
  onRefresh, onResults, onLibrary, papers,
}) {
  const [saved, setSaved] = useState('');
  const busy = !!action || isActiveRun(run);
  const update = (name, value) => setOptions((previous) => ({ ...previous, [name]: value }));
  return <>
    <PageHeading title="Analysis">Run a bounded analysis of one to three reviewed papers.</PageHeading>
    {mutationError && <Notice kind="error">{mutationError}</Notice>}
    <div className={`analysis-grid${runId ? ' analysis-grid--has-run' : ''}`}>
      <div className="analysis-controls">
        <section className="surface form-panel">
          <h2>Run setup</h2>
          <form className="run-form" onSubmit={(event) => { event.preventDefault(); if (!busy && selection.length) onStart(); }}>
            <ScopeField id="run-scope" mode={options.provenance_mode} onMode={onMode} />
            <label className="field"><span>Analysis title <small>Optional</small></span>
              <input value={options.question} maxLength={1000} onChange={(event) => update('question', event.target.value)} />
              <small>Used as a label for the run.</small>
            </label>
            <div className="setup-selection">
              <div className="section-title"><h3>Selected papers</h3>
                <button type="button" className="text-button" onClick={onLibrary}>Open library</button></div>
              <SelectedPapers selection={selection} remove={onSelectionChange} />
            </div>
            <details className="advanced">
              <summary>Advanced settings</summary>
              <div className="limits">
                {limitFields.map(([key, text, maximum]) => <label className="field" key={key}><span>{text}</span>
                  <select value={options[key]} onChange={(event) => update(key, Number(event.target.value))}>
                    {Array.from({ length: maximum }, (_, index) => index + 1).map((value) => <option key={value}>{value}</option>)}
                  </select>
                </label>)}
              </div>
              <label className="checkbox-field"><input type="checkbox" checked={options.include_critic}
                onChange={(event) => update('include_critic', event.target.checked)} /> Include Devil’s Advocate</label>
            </details>
            <button type="submit" className="button button--primary" disabled={busy || !selection.length}>
              {action === 'starting' ? 'Starting…' : 'Run analysis'}
            </button>
          </form>
          <div className="upload-run">
            <FilesButton secondary label={action === 'uploading' ? 'Uploading PDF…' : 'Upload a PDF for analysis'} disabled={busy}
              onFiles={([file]) => onStart(file, isPdf(file))} />
            <p className="small muted">A new paper waits for provenance review before processing.</p>
          </div>
        </section>
        <section className="surface resume-panel">
          <h2>Open a saved run</h2>
          <form className="inline-form" onSubmit={(event) => { event.preventDefault(); if (saved.trim()) onOpen(saved); }}>
            <label className="sr-only" htmlFor="saved-run-id">Saved run ID</label>
            <input id="saved-run-id" value={saved} maxLength={128} onChange={(event) => setSaved(event.target.value)} placeholder="analysis:…" />
            <button type="submit" className="button button--secondary" disabled={!saved.trim() || !!action}>Open run</button>
          </form>
        </section>
      </div>
      <RunProgress run={run} runId={runId} error={runningError} papers={papers} action={action}
        onRefresh={onRefresh} onContinue={onContinue} onResults={onResults} />
    </div>
  </>;
}
