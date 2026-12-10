import { useEffect, useRef, useState } from 'react';
import { getProgress, getResults } from './services/apiClient';
import { pollDelay, resultRevision } from './analysisState';

const storageKey = 'research-plus.run';

function initialRun() {
  const linked = new URLSearchParams(window.location.search).get('run');
  if (linked) return linked;
  try { return window.localStorage.getItem(storageKey) || ''; }
  catch { return ''; }
}

export function useAnalysisRun(showResults) {
  const [runId, setRunId] = useState(initialRun);
  const [progress, setProgress] = useState(null);
  const [results, setResults] = useState(null);
  const [progressError, setProgressError] = useState('');
  const [resultsError, setResultsError] = useState('');
  const [resultLoading, setResultLoading] = useState(false);
  const [following, setFollowing] = useState(false);
  const [requestVersion, setRequestVersion] = useState(0);
  const waiting = useRef(null);

  function refresh() {
    setProgressError('');
    setResultsError('');
    setRequestVersion((version) => version + 1);
  }

  function open(id, submittedRun = null) {
    const next = id.trim();
    if (!next) return;
    waiting.current = null;
    setFollowing(false);
    if (next !== runId) {
      setProgress(submittedRun);
      setResults(null);
      setRunId(next);
    }
    try {
      window.localStorage.setItem(storageKey, next);
      const url = new URL(window.location.href);
      url.searchParams.set('run', next);
      window.history.replaceState(null, '', url);
    } catch { /* Recovery still works by entering the run ID. */ }
    refresh();
  }

  function followContinuation(previous) {
    waiting.current = { id: previous.run_id, updatedAt: previous.updated_at, until: Date.now() + 8000 };
    setFollowing(true);
    refresh();
  }

  useEffect(() => {
    if (!runId) return undefined;
    const controller = new AbortController();
    let timer;

    async function poll() {
      try {
        const snapshot = await getProgress(runId, controller.signal);
        if (controller.signal.aborted) return;
        setProgress(snapshot);
        setProgressError('');
        const expected = waiting.current;
        const stillStarting = expected?.id === runId && snapshot.updated_at === expected.updatedAt && Date.now() < expected.until;
        if (!stillStarting) {
          waiting.current = null;
          setFollowing(false);
        }
        const delay = pollDelay(snapshot, stillStarting);
        if (delay !== null) timer = setTimeout(poll, delay);
      } catch (error) {
        if (!controller.signal.aborted) {
          waiting.current = null;
          setFollowing(false);
          setProgressError(error.message);
        }
      }
    }

    // A refresh or a new run cancels any outstanding poll before starting another.
    timer = setTimeout(poll, 0);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [runId, requestVersion]);

  const revision = resultRevision(progress);
  useEffect(() => {
    if (!showResults || !runId || !revision) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setResultLoading(true);
      try {
        const data = await getResults(runId, controller.signal);
        if (!controller.signal.aborted) {
          setResults(data);
          setResultsError('');
        }
      } catch (error) {
        if (!controller.signal.aborted) setResultsError(error.message);
      } finally {
        if (!controller.signal.aborted) setResultLoading(false);
      }
    }, 0);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [runId, showResults, revision, requestVersion]);

  return { runId, progress, results, progressError, resultsError, resultLoading, following, open, refresh, followContinuation };
}
