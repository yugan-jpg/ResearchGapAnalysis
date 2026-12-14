import { describe, expect, it } from 'vitest';
import { assessmentView, paperSelection, paperSelectionIssue, pollDelay, resultRevision, selectedPapers } from './analysisState';

describe('analysis states', () => {
  it('allows at most three processed papers with matching reviewed provenance', () => {
    const paper = { id: 'new', status: 'processed', provenance: 'genuine' };
    const unknown = { ...paper, provenance: 'unknown' };
    const synthetic = { ...paper, provenance: 'synthetic' };
    const processing = { ...paper, status: 'processing' };
    expect(paperSelectionIssue(unknown, 'genuine')).toMatch(/provenance review/);
    expect(paperSelectionIssue(processing, 'genuine')).toMatch(/finish processing/);
    expect(paperSelectionIssue(synthetic, 'genuine')).toMatch(/Switch to Synthetic papers/);
    for (const blocked of [unknown, synthetic, processing]) expect(paperSelection([], blocked, 'genuine', true)).toEqual([]);
    expect(paperSelection([], synthetic, 'synthetic', true)).toEqual(['new']);
    expect(paperSelection(['a', 'b'], paper, 'genuine', true)).toEqual(['a', 'b', 'new']);
    expect(paperSelection(['a', 'b', 'c'], paper, 'genuine', true)).toEqual(['a', 'b', 'c']);
    expect(paperSelection(['new'], paper, 'genuine', true)).toEqual(['new']);
    expect(paperSelection(['new'], paper, 'genuine', false)).toEqual([]);
  });

  it('frees slots when refreshed metadata invalidates selected papers', () => {
    const genuine = { status: 'processed', provenance: 'genuine' };
    const papers = [{ ...genuine, id: 'a', provenance: 'unknown' }, { ...genuine, id: 'b' }, { ...genuine, id: 'd' }];
    const remaining = selectedPapers(['a', 'b', 'c'], papers, 'genuine').map(({ id }) => id);
    expect(remaining).toEqual(['b']);
    expect(paperSelection(remaining, papers[2], 'genuine', true)).toEqual(['b', 'd']);
    expect(selectedPapers(['b', 'd'], papers, 'synthetic')).toEqual([]);
  });

  it('polls active runs and honors quota waits and terminal outcomes', () => {
    expect(pollDelay({ status: 'running' })).toBe(2500);
    expect(pollDelay({ status: 'paused', retry_after_seconds: 45 })).toBe(45150);
    expect(pollDelay({ status: 'partial', retry_after_seconds: 60 })).toBe(60150);
    expect(pollDelay({ status: 'awaiting_provenance' })).toBeNull();
    expect(pollDelay({ status: 'paused', can_continue: true })).toBeNull();
    expect(pollDelay({ status: 'partial' })).toBeNull();
    expect(pollDelay({ status: 'partial', can_continue: true }, true)).toBe(2500);
  });

  it('changes the results revision only when relevant stage work or terminal status changes', () => {
    const progress = { run_id: 'run', status: 'running', updated_at: 'initial', stages: [
      { stage: 'embeddings', status: 'running', units: [] },
      { stage: 'gap_generation', status: 'pending', units: [] },
    ] };
    expect(resultRevision({ ...progress, updated_at: 'later' })).toBe(resultRevision(progress));
    const finishedGap = { ...progress, stages: [progress.stages[0], {
      stage: 'gap_generation', status: 'completed',
      units: [{ key: 'paper', status: 'completed', details: { gap_ids: ['gap:one'] } }],
    }] };
    expect(resultRevision(finishedGap)).not.toBe(resultRevision(progress));
    expect(resultRevision({ ...finishedGap, status: 'partial' })).not.toBe(resultRevision(finishedGap));
  });

  it('distinguishes an unavailable or skipped assessment from a scientific finding', () => {
    const rejection = { verdict: 'rejected' };
    expect(assessmentView({ current: false, status: 'stale', result: rejection }, null).result).toBeNull();
    expect(assessmentView(null, { status: 'failed', reason: 'rate_limited' }).status).toBe('failed');
    const limited = { status: 'failed', failure_reason: 'rate_limited' };
    expect(assessmentView(limited, { status: 'deferred', reason: 'rate_limited' })).toMatchObject({ status: 'deferred', result: null });
    expect(assessmentView(limited, { status: 'failed', reason: 'assessment_quota_retry_exhausted' }).reason).toMatch(/after the assessment retry/);
    expect(assessmentView(null, null, true).status).toBe('skipped');
    expect(assessmentView(null, null).status).toBe('missing');
    expect(assessmentView({ current: true, status: 'completed', result: rejection }, null).result).toEqual(rejection);
  });
});
