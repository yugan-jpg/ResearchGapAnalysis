export const STAGES = [
  ['ingestion', 'PDF intake'],
  ['embeddings', 'Embeddings'],
  ['claim_extraction', 'Claim extraction & verification'],
  ['structural_similarity', 'Structural similarity'],
  ['contradiction_detection', 'Contradiction detection'],
  ['gap_generation', 'Gap generation'],
  ['feasibility', 'Feasibility'],
  ['devils_advocate', 'Devil’s Advocate'],
  ['ranking', 'Ranking'],
];

export const DEFAULT_OPTIONS = {
  provenance_mode: 'genuine',
  question: '',
  max_chunks_per_paper: 2,
  max_comparisons: 2,
  max_assessments: 3,
  include_critic: true,
};

export const label = (value) => value ? String(value).replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase()) : '';
export const paperTitle = (paper) => paper?.title || paper?.filename || 'Untitled paper';
export const MAX_SELECTED_PAPERS = 3;
export const isActiveRun = (run) => ['queued', 'running'].includes(run?.status);
export const isTerminalRun = (run) => ['completed', 'partial', 'failed'].includes(run?.status);
export const isPdf = (file) => file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');

export function paperSelectionIssue(paper, mode) {
  if (paper?.status !== 'processed') return 'This paper must finish processing before you can select it.';
  if (paper.provenance !== 'genuine' && paper.provenance !== 'synthetic') return 'Complete provenance review to select this paper.';
  if (paper.provenance !== mode) return `Switch to ${label(paper.provenance)} papers to select this paper.`;
  return '';
}

export function selectedPapers(ids, papers, mode) {
  return ids.map((id) => papers.find((paper) => paper.id === id)).filter((paper) => !paperSelectionIssue(paper, mode));
}

export function paperSelection(ids, paper, mode, checked) {
  if (!paper) return ids;
  if (!checked) return ids.filter((id) => id !== paper.id);
  if (paperSelectionIssue(paper, mode) || ids.includes(paper.id) || ids.length >= MAX_SELECTED_PAPERS) return ids;
  return [...ids, paper.id];
}

export function analysisOptions(options) {
  const question = options.question.trim();
  return { ...options, question: question || undefined };
}

const reasons = {
  pass_limit: 'This batch reached its work limit. Continue to start the next batch.',
  additional_work: 'Additional work remains. Continue from the saved checkpoint.',
  worker_interrupted: 'The worker stopped. Continue from the saved checkpoint.',
  worker_busy: 'Another analysis is using the worker. Continue when it is available.',
  rate_limited: 'Provider quota paused this work.',
  assessment_quota_retry_exhausted: 'Provider quota was still unavailable after the assessment retry.',
  earlier_quota_limit: 'A quota limit in an earlier assessment prevented this step.',
  provenance_review_required: 'An operator must review the paper’s provenance before analysis.',
  provenance_mismatch: 'This paper’s provenance does not match the analysis scope.',
  no_trusted_claims: 'No independently verified claims were available in this batch.',
  no_trusted_limitation_anchor: 'No eligible limitation claim was available.',
  gap_token_budget_exceeded: 'The required evidence and completion reserve exceed the safe token budget. Waiting for quota will not help.',
  no_gap_candidates: 'This evidence did not yield any candidate gaps.',
  some_stages_incomplete: 'Some stages could not finish. Available results are shown.',
  scientific_validation_rejected: 'The assessment did not pass scientific validation.',
  response_schema_rejected: 'The assessment response did not match the required structure.',
  rebuttal_interrupted: 'The rebuttal was interrupted.',
  debate_interrupted: 'The debate was interrupted before a review could be saved.',
  rebuttal_token_budget: 'The rebuttal could not fit within the model’s token budget.',
  rebuttal_context_budget: 'The rebuttal could not fit within the evidence context budget.',
  provider_json_validate_failed: 'The provider rejected the assessment output format.',
  feasibility_token_budget: 'The feasibility request exceeded the safe token budget.',
  critic_token_budget: 'The required evidence exceeded the critic’s token budget.',
  candidate_grounding_conflict: 'The source reports external validation. The proposed question needs a narrower premise.',
  provider_unavailable: 'The model provider was unavailable.',
  storage_unavailable: 'Analysis storage was unavailable.',
};

export const explain = (code) => reasons[code] || label(code);

export function pollDelay(run, waitingForStart = false) {
  if (isActiveRun(run) || waitingForStart) return 2500;
  if (['paused', 'partial'].includes(run?.status) && run.retry_after_seconds > 0) {
    return Math.max(2500, run.retry_after_seconds * 1000 + 150);
  }
  return null;
}

export function resultRevision(run) {
  if (!run) return null;
  const stages = run.stages.filter(({ stage }) => ['gap_generation', 'feasibility', 'devils_advocate', 'ranking'].includes(stage));
  return JSON.stringify([run.run_id, isTerminalRun(run) ? run.status : '', stages.map(({ stage, status, units }) => [
    stage, status, units.map(({ key, status: unitStatus, reason, details }) => [
      key, unitStatus, reason, details?.gap_ids, details?.assessment_id,
    ]),
  ])]);
}

export function assessmentView(assessment, outcome, stageSkipped = false) {
  if (assessment?.current === true && assessment.status === 'completed' && assessment.result) {
    return { status: 'completed', reason: null, result: assessment.result };
  }
  if (outcome?.status === 'deferred') {
    return { status: 'deferred', reason: explain(outcome.reason), result: null };
  }
  if (assessment?.status === 'stale' || (outcome?.status === 'completed' && !assessment?.result)) {
    return { status: 'unavailable', reason: 'The saved assessment is no longer available as current evidence.', result: null };
  }
  const status = assessment?.status || outcome?.status || (stageSkipped ? 'skipped' : 'missing');
  return { status, reason: explain(outcome?.reason || assessment?.failure_reason), result: null };
}
