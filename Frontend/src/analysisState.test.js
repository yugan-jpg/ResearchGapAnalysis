import { describe, expect, it } from 'vitest';
import { assessmentView, eligible, paperSelection, pollDelay, resultRevision } from './analysisState';

describe('analysis states', () => {
  it('allows at most three processed papers with matching reviewed provenance', () => {
    const paper = { id: 'new', status: 'processed', provenance: 'unknown' };
    expect(eligible(paper, 'genuine')).toBe(false);
    expect(eligible({ ...paper, status: 'processing', provenance: 'genuine' }, 'genuine')).toBe(false);
    expect(paperSelection([], { ...paper, provenance: 'synthetic' }, 'genuine')).toEqual([]);
    expect(paperSelection(['a', 'b', 'c'], { ...paper, provenance: 'genuine' }, 'genuine')).toEqual(['a', 'b', 'c']);
    expect(paperSelection(['new'], { ...paper, provenance: 'genuine' }, 'genuine')).toEqual([]);
  });

  it('polls active runs and honors quota waits and terminal outcomes', () => {
    expect(pollDelay({ status: 'running' })).toBe(2500);
    expect(pollDelay({ status: 'paused', retry_after_seconds: 45 })).toBe(45150);
    expect(pollDelay({ status: 'awaiting_provenance' })).toBeNull();
    expect(pollDelay({ status: 'paused', can_continue: true })).toBeNull();
    expect(pollDelay({ status: 'partial' }, true)).toBeNull();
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
    expect(assessmentView(null, null, true).status).toBe('skipped');
    expect(assessmentView(null, null).status).toBe('missing');
    expect(assessmentView({ current: true, status: 'completed', result: rejection }, null).result).toEqual(rejection);
  });
});
