import { useEffect, useRef, useState } from 'react';
import { Analysis, Library } from './Workspace';
import { Results } from './Results';
import { DEFAULT_OPTIONS, analysisOptions, isActiveRun, isPdf, paperSelection, selectedPapers } from './analysisState';
import { useAnalysisRun } from './useAnalysisRun';
import { continueAnalysis, listPapers, startAnalysis, uploadAndStartAnalysis, uploadPapers } from './services/apiClient';

const views = [['library', 'Paper Library'], ['analysis', 'Analysis'], ['results', 'Results']];

function currentView() {
  const route = window.location.hash.slice(1);
  if (views.some(([key]) => key === route)) return route;
  return !route && new URLSearchParams(window.location.search).has('run') ? 'results' : 'library';
}

export default function App({ accessControls, accessError }) {
  const [view, setView] = useState(currentView);
  const [{ papers, selectedIds, options }, setPaperSetup] = useState({ papers: [], selectedIds: [], options: DEFAULT_OPTIONS });
  const [total, setTotal] = useState(0);
  const [loadedThrough, setLoadedThrough] = useState(0);
  const [libraryError, setLibraryError] = useState('');
  const [libraryLoading, setLibraryLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState(null);
  const [action, setAction] = useState('');
  const [mutationError, setMutationError] = useState('');
  const run = useAnalysisRun(view === 'results');
  const libraryRequest = useRef(null);
  const mutation = useRef(false);
  const uploadingFiles = useRef(false);
  const workspace = useRef(null);

  function navigate(next) {
    if (window.location.hash !== '#' + next) window.location.hash = next;
    setView(next);
  }

  async function loadLibrary(skip = 0) {
    libraryRequest.current?.abort();
    const controller = new AbortController();
    libraryRequest.current = controller;
    setLibraryLoading(true);
    setLibraryError('');
    try {
      const { papers: rows, total: count } = await listPapers({ skip, signal: controller.signal });
      if (controller.signal.aborted) return;
      setPaperSetup((current) => {
        const nextPapers = skip ? [...new Map([...current.papers, ...rows].map((paper) => [paper.id, paper])).values()] : rows;
        const nextIds = selectedPapers(current.selectedIds, nextPapers, current.options.provenance_mode).map(({ id }) => id);
        return { ...current, papers: nextPapers, selectedIds: nextIds };
      });
      setTotal(count);
      setLoadedThrough(skip + rows.length);
    } catch (error) {
      if (!controller.signal.aborted) setLibraryError(error.message);
    } finally {
      if (!controller.signal.aborted) setLibraryLoading(false);
    }
  }

  useEffect(() => {
    const initial = setTimeout(() => loadLibrary(), 0);
    const onHash = () => setView(currentView());
    window.addEventListener('hashchange', onHash);
    return () => {
      clearTimeout(initial);
      libraryRequest.current?.abort();
      window.removeEventListener('hashchange', onHash);
    };
  }, []);

  const selection = selectedPapers(selectedIds, papers, options.provenance_mode);

  function setOptions(update) {
    setPaperSetup((current) => ({ ...current, options: update(current.options) }));
  }

  function changeMode(mode) {
    setPaperSetup((current) => ({
      ...current,
      options: { ...current.options, provenance_mode: mode },
      selectedIds: selectedPapers(current.selectedIds, current.papers, mode).map(({ id }) => id),
    }));
  }

  function setPaperSelected(id, checked) {
    setPaperSetup((current) => {
      const paper = current.papers.find((paper) => paper.id === id);
      const nextIds = paperSelection(current.selectedIds, paper, current.options.provenance_mode, checked);
      return { ...current, selectedIds: nextIds };
    });
  }

  async function onUpload(files) {
    if (uploadingFiles.current) return;
    const pdfs = files.filter(isPdf);
    if (!pdfs.length) {
      setUploadMessage({ kind: 'error', text: 'Choose a text-based PDF.' });
      return;
    }
    uploadingFiles.current = true;
    setUploading(true);
    setUploadMessage(null);
    try {
      const { papers: added, failures } = await uploadPapers(pdfs);
      const duplicates = failures.filter(({ error }) => error.status === 409 && error.details?.detail?.paper_id);
      const failed = failures.filter((entry) => !duplicates.includes(entry));
      const notes = [];
      if (added.length) notes.push(added.length === 1 ? 'One PDF uploaded and awaiting review.' : added.length + ' PDFs uploaded and awaiting review.');
      if (duplicates.length) notes.push('Already in the library: ' + duplicates.map(({ filename }) => filename).join(', ') + '.');
      if (files.length > pdfs.length) notes.push('Only PDF files were uploaded.');
      notes.push(...failed.map(({ filename, error }) => filename + ' — ' + error.message));
      setUploadMessage({ kind: failed.length ? 'error' : 'normal', text: notes.join(' ') });
      if (added.length || duplicates.length) await loadLibrary();
    } finally {
      uploadingFiles.current = false;
      setUploading(false);
    }
  }

  async function onStart(file, validPdf = true) {
    if (mutation.current || run.following || isActiveRun(run.progress)) return;
    if (file && !validPdf) {
      setMutationError('Choose a text-based PDF.');
      return;
    }
    if (!file && !selection.length) return;
    mutation.current = true;
    setAction(file ? 'uploading' : 'starting');
    setMutationError('');
    try {
      const request = analysisOptions(options);
      const progress = file ? await uploadAndStartAnalysis(file, request)
        : await startAnalysis({ ...request, paper_ids: selection.map(({ id }) => id) });
      run.open(progress.run_id, progress);
      if (file) void loadLibrary();
    } catch (error) {
      setMutationError(error.message);
    } finally {
      mutation.current = false;
      setAction('');
    }
  }

  async function onContinue() {
    if (mutation.current || run.following || !run.progress?.can_continue) return;
    mutation.current = true;
    setAction('continuing');
    setMutationError('');
    try {
      await continueAnalysis(run.runId);
      run.followContinuation(run.progress);
    } catch (error) {
      setMutationError(error.message);
      if (error.status === 409 || error.status === 429) run.refresh();
    } finally {
      mutation.current = false;
      setAction('');
    }
  }

  function checkProgress() {
    setMutationError('');
    run.refresh();
    if (run.progress?.status === 'awaiting_provenance') void loadLibrary();
  }

  const activeAction = action || (run.following ? 'continuing' : '');

  return <>
    <a className="skip-link" href="#workspace" onClick={(event) => { event.preventDefault(); workspace.current?.focus(); }}>Skip to workspace</a>
    <header className="masthead">
      <div className="masthead-inner">
        <a href="#library" className="wordmark" onClick={() => navigate('library')}>Research<span>+</span></a>
        <nav aria-label="Primary navigation">{views.map(([key, title]) =>
          <a href={'#' + key} key={key} aria-current={view === key ? 'page' : undefined}
            onClick={() => navigate(key)}>{title}</a>)}</nav>
        {accessControls}
      </div>
    </header>
    <main id="workspace" tabIndex={-1} ref={workspace} className="workspace">
      {accessError && <p className="notice notice--error" role="alert">{accessError}</p>}
      {view === 'library' && <Library papers={papers} total={total} selection={selection} mode={options.provenance_mode}
        onMode={changeMode} onSelectionChange={setPaperSelected} onAnalysis={() => navigate('analysis')} loadPapers={() => loadLibrary()}
        loadMore={() => loadLibrary(loadedThrough)} loading={libraryLoading} error={libraryError} uploading={uploading}
        uploadMessage={uploadMessage} onUpload={onUpload} />}
      {view === 'analysis' && <Analysis options={options} setOptions={setOptions} onMode={changeMode} selection={selection}
        onSelectionChange={setPaperSelected}
        run={run.progress} runId={run.runId} runningError={run.progressError} mutationError={mutationError} action={activeAction}
        onStart={onStart} onContinue={onContinue} onOpen={(id) => { setMutationError(''); run.open(id); }} onRefresh={checkProgress}
        onResults={() => navigate('results')} onLibrary={() => navigate('library')} papers={papers} />}
      {view === 'results' && <Results key={run.runId} runId={run.runId} progress={run.progress} data={run.results}
        error={run.resultsError || run.progressError} loading={run.resultLoading} papers={papers}
        onRefresh={run.refresh} onAnalysis={() => navigate('analysis')} />}
    </main>
  </>;
}
