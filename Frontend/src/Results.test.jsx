import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Assessments } from './Results';

const review = (rationale, reference) => ({
  verdict: 'requires_revision',
  verdict_reason: { rationale, evidence_refs: [] },
  concerns: [{ rationale: 'A scoped concern', evidence_refs: [reference], context_refs: ['S1'] }],
  recommended_revisions: ['Compare matched groups'],
});

function render(critic) {
  return renderToStaticMarkup(<Assessments candidate={{ critic: {
    current: true, status: 'completed', model_name: 'qwen/qwen3.8-27b', retrieval: { status: 'incomplete' }, ...critic,
  } }} run={{ stages: [], request: {} }} showEvidence={() => {}} />);
}

describe('advisory debates', () => {
  it('renders both model arguments and their linked citations', () => {
    const html = render({
      result: review('Final advisory conclusion', 'R1'),
      debate: { status: 'completed', model_name: 'openai/gpt-oss-120b',
        initial_review: review('Initial objection', 'L1'), omitted_retrieved_claims: 2 },
    });
    for (const text of ['Initial objection', 'Final advisory conclusion', 'Responses to objections',
      'Inspect critic source L1', 'Inspect critic source R1', 'openai/gpt-oss-120b', 'Search coverage: Incomplete']) {
      expect(html).toContain(text);
    }
    expect(html.match(/aria-label="Inspect critic context S1"/g)).toHaveLength(2);
    expect(html).not.toContain('Inspect critic source S1');
  });

  it('shows the initial review with a distinct incomplete debate message', () => {
    const html = render({ result: review('Saved initial review', 'L1'),
      debate: { status: 'incomplete', failure_reason: 'rebuttal_token_budget' } });
    expect(html).toContain('Debate incomplete');
    expect(html).toContain('Saved initial review');
    expect(html).not.toContain('Rebuttal and advisory conclusion');
  });
});
