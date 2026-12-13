import { useEffect, useRef, useState } from 'react';
import { assessmentView, explain, label, paperTitle } from './analysisState';
import { Notice, PageHeading, Status } from './Workspace';

const tabs = [['overview', 'Overview'], ['evidence', 'Evidence'], ['assessments', 'Assessments'], ['ranking', 'Ranking']];
const score = new Intl.NumberFormat('en', { maximumFractionDigits: 2 });

function TextList({ title, values }) {
  if (!values?.length) return null;
  return <div className="inspector-section">
    <h3>{title}</h3>
    <ul className="reading-list">{values.map((value, index) => <li key={index}>{value}</li>)}</ul>
  </div>;
}

function EvidenceLinks({ refs, source = 'gap', showEvidence, contextual = false }) {
  if (!refs?.length) return null;
  const description = contextual ? 'critic context' : source === 'critic' ? 'critic source' : 'candidate source';
  return <div className="evidence-links" aria-label={contextual ? 'Contextual citations' : 'Evidence references'}>{refs.map((ref) =>
    <button type="button" key={ref} className="evidence-ref" onClick={() => showEvidence(source, ref)}
      aria-label={`Inspect ${description} ${ref}`}>{contextual ? `Context ${ref}` : ref}</button>)}</div>;
}

function CriticLinks({ note, showEvidence }) {
  return <>
    <EvidenceLinks refs={note?.evidence_refs} source="critic" showEvidence={showEvidence} />
    <EvidenceLinks refs={note?.context_refs} source="critic" showEvidence={showEvidence} contextual />
  </>;
}

function Overview({ gap, showEvidence }) {
  const limitation = gap.limitation_analysis;
  return <div className="reading-content">
    {gap.description && gap.description !== gap.research_question && gap.description !== limitation?.why_unresolved
      && <p className="lead">{gap.description}</p>}
    {gap.unresolved_question && gap.unresolved_question !== gap.research_question && gap.unresolved_question !== gap.description &&
      <div className="inspector-section"><h3>Unresolved question</h3><p>{gap.unresolved_question}</p></div>}
    {!!gap.assertions?.length && <div className="inspector-section"><h3>Supporting statements</h3>
      <ul className="reading-list">{gap.assertions.map((assertion, index) => <li key={index}>{assertion.text}
        <EvidenceLinks refs={assertion.evidence_refs} showEvidence={showEvidence} /></li>)}</ul></div>}
    {limitation?.why_unresolved &&
      <div className="inspector-section"><h3>Documented limitation</h3><p>{limitation.why_unresolved}</p>
        <EvidenceLinks refs={limitation.anchor_refs} showEvidence={showEvidence} /></div>}
    {limitation?.affected_inference && <div className="inspector-section"><h3>Affected inference</h3><p>{limitation.affected_inference}</p></div>}
    {limitation?.observable_outcome && <div className="inspector-section"><h3>Proposed observable outcome</h3><p>{limitation.observable_outcome}</p></div>}
    <TextList title="Scope and limitations" values={gap.scope_limitations} />
    <TextList title="Assumptions to check" values={limitation?.unsupported_assumptions} />
    {gap.novelty_statement && <div className="inspector-section"><h3>Novelty scope</h3><p>{gap.novelty_statement}</p></div>}
  </div>;
}

function Quotation({ citation, purpose, paper, elementId }) {
  const kind = citation.evidence_type || citation.kind;
  const title = citation.paper_title || (paper && paperTitle(paper)) || citation.paper_id;
  const provenance = [
    ['Paper ID', citation.paper_id], ['Chunk ID', citation.chunk_id],
    ['Claim ID', citation.claim_id], ['Comparison ID', citation.comparison_id],
  ].filter(([, value]) => value);
  return <article className="quotation" id={elementId} tabIndex={-1}>
    <div className="quotation-heading">
      <div><h4>{title}</h4><span className="muted small">Page {citation.page_number}</span></div>
      <div className="citation-tags">
        {purpose && <span className="tag">{purpose}</span>}
        <span className="tag">{kind === 'source_context' ? 'Context passage' : kind === 'trusted_claim' ? 'Trusted claim' : 'Comparison evidence'}</span>
        <code>{citation.reference}</code>
      </div>
    </div>
    <blockquote>{citation.quote}</blockquote>
    <details className="source-details"><summary>Source identifiers</summary>
      <dl>{provenance.map(([name, value]) => <div key={name}><dt>{name}</dt><dd><code>{value}</code></dd></div>)}</dl>
    </details>
  </article>;
}

function Evidence({ candidate, papers, target }) {
  const { gap, critic } = candidate;
  const sources = gap.evidence || [];
  const criticSources = critic?.current && critic.result ? critic.evidence || [] : [];
  const missing = target && !(target.source === 'critic' ? criticSources : sources).some(({ reference }) => reference === target.ref);
  return <div className="reading-content">
    {missing && <Notice>This citation is unavailable in the current evidence snapshot.</Notice>}
    <h3>Candidate evidence</h3>
    {!sources.length && <p className="muted">No source quotations were returned.</p>}
    {sources.map((citation) => <Quotation key={citation.reference} citation={citation}
      paper={papers.find(({ id }) => id === citation.paper_id)} elementId={`evidence-gap-${citation.reference}`}
      purpose={gap.supporting_refs?.includes(citation.reference) ? 'Supporting'
        : gap.qualifying_refs?.includes(citation.reference) ? 'Qualifying' : null} />)}
    {criticSources.length > 0 && <div className="inspector-section"><h3>Devil’s Advocate evidence</h3>
      {criticSources.map((citation) => <Quotation key={citation.reference} citation={citation}
        paper={papers.find(({ id }) => id === citation.paper_id)} elementId={`evidence-critic-${citation.reference}`}
        purpose={citation.kind === 'source_context' ? 'Qualifying context'
          : citation.origin === 'retrieved' ? 'Retrieved trusted claim' : 'Original trusted claim'} />)}</div>}
  </div>;
}

function Feasibility({ data, showEvidence }) {
  if (!data) return null;
  return <>
    <div className="assessment-summary"><Status value={data.classification} />
      <p>{data.reasoning}</p></div>
    {data.suggested_methodology && <div className="inspector-section"><h4>Suggested methodology</h4><p>{data.suggested_methodology}</p></div>}
    <TextList title="Unverified requirements" values={data.unknown_requirements} />
    <TextList title="Obstacles" values={data.obstacles} />
    {data.dimensions && <details className="assessment-details"><summary>Feasibility dimensions</summary>
      <ul className="judgment-list">{Object.entries(data.dimensions).map(([name, dimension]) => <li key={name}>
        <div><strong>{label(name)}</strong><Status value={dimension.status} /></div>
        <p>{dimension.reasoning}</p><EvidenceLinks refs={dimension.evidence_refs} showEvidence={showEvidence} />
      </li>)}</ul>
    </details>}
    <details className="assessment-details"><summary>Data, resources, and ethics</summary>
      <TextList title="Datasets" values={data.datasets} />
      <TextList title="Technical resources" values={data.technical_resources} />
      <TextList title="Ethical considerations" values={data.ethical_considerations} />
    </details>
  </>;
}

function Critique({ data, record, showEvidence, response = false }) {
  const finding = data.verdict_reason;
  const advisory = Array.isArray(data.concerns);
  const verdict = advisory && data.verdict === 'supported' ? 'worth_exploring' : data.verdict;
  const judgments = [
    ['Evidence sufficiency', data.evidence_sufficiency], ['Corpus novelty', data.novelty], ['Scientific significance', data.scientific_significance],
  ].filter(([, value]) => value);
  return <>
    <div className="assessment-summary"><Status value={verdict} />
      <p>{finding?.rationale}</p><CriticLinks note={finding} showEvidence={showEvidence} />
      {record?.retrieval && <p className="muted small">Search coverage: {label(record.retrieval.status)}</p>}
      {advisory && record && <p className="muted small">Novelty remains unverified.</p>}
    </div>
    {!!judgments.length && <ul className="judgment-list">
      {judgments.map(([name, item]) => <li key={name}><div><strong>{name}</strong><Status value={item.status} /></div>
        <p>{item.rationale}</p><EvidenceLinks refs={item.evidence_refs} source="critic" showEvidence={showEvidence} /></li>)}
    </ul>}
    {!!data.premises?.length && <details className="assessment-details"><summary>Premise judgments</summary>
      <ul className="judgment-list">{data.premises.map((item, index) => <li key={item.premise_id || index}>
        <div><strong>{item.premise}</strong><Status value={item.status} /></div>
        <p>{item.rationale}</p><EvidenceLinks refs={item.evidence_refs} source="critic" showEvidence={showEvidence} />
      </li>)}</ul>
    </details>}
    {[[response ? 'Responses to objections' : 'Concerns', data.concerns], ['Material objections', data.material_objections], ['Unresolved concerns', data.unresolved_concerns],
      ['Alternative explanations', data.alternative_explanations], ['Feasibility objections', data.feasibility_objections]]
      .filter(([, items]) => items?.length).map(([name, items]) => <div className="inspector-section" key={name}>
        <h4>{name}</h4><ul className="reading-list">{items.map((item, index) => <li key={index}>{item.rationale}
          <CriticLinks note={item} showEvidence={showEvidence} /></li>)}</ul>
      </div>)}
    <TextList title="Recommended revisions" values={data.recommended_revisions} />
  </>;
}

export function Assessments({ candidate, run, showEvidence }) {
  const feasibility = assessmentView(candidate.feasibility, candidate.feasibility_outcome,
    run.stages.some((stage) => stage.stage === 'feasibility' && stage.status === 'skipped'));
  const critic = assessmentView(candidate.critic, candidate.critic_outcome, run.request.include_critic === false
    || run.stages.some((stage) => stage.stage === 'devils_advocate' && stage.status === 'skipped'));
  const debate = candidate.critic?.debate;
  return <div className="reading-content">
    <section className="assessment-block">
      <div className="section-title"><h3>Preliminary feasibility</h3><Status value={feasibility.status} /></div>
      {feasibility.result ? <Feasibility data={feasibility.result} showEvidence={showEvidence} />
        : <p className="muted">{feasibility.reason || 'No current feasibility assessment for this candidate.'}</p>}
    </section>
    <section className="assessment-block">
      <div className="section-title"><h3>Devil’s Advocate</h3><Status value={critic.status} /></div>
      {critic.result ? <>
        {debate?.status === 'completed' && <>
          <h4>Initial review · {candidate.critic.model_name}</h4>
          <Critique data={debate.initial_review} showEvidence={showEvidence} />
          <h4>Rebuttal and advisory conclusion · {debate.model_name}</h4>
          <p className="muted small">Both views are advisory. The ranking uses the rebuttal’s recommendation.</p>
          {debate.omitted_retrieved_claims > 0 && <p className="muted small">
            Retrieved claims outside the rebuttal budget: {debate.omitted_retrieved_claims}
          </p>}
        </>}
        {debate?.status === 'incomplete' && <Notice>
          Debate incomplete. The initial review is available. {explain(debate.failure_reason)}
        </Notice>}
        <Critique data={critic.result} record={candidate.critic} showEvidence={showEvidence} response={debate?.status === 'completed'} />
      </> : <>
        <p className="muted">{critic.reason || (critic.status === 'skipped' ? 'The critic was skipped for this candidate.'
          : 'No current critic judgment for this candidate.')}</p>
        {candidate.critic?.retrieval && <p className="muted small">Search coverage: {label(candidate.critic.retrieval.status)}</p>}
      </>}
    </section>
  </div>;
}

function Ranking({ datum, showEvidence }) {
  return <div className="reading-content">
    <div className="section-title"><h3>Ranking factors</h3><span className="muted small">{datum.assessed_weight} of 100 weight assessed</span></div>
    <p className="muted">The score prioritizes candidates for review within the available evidence.</p>
    <ul className="factor-list">{datum.factors.map((factor) => <li key={factor.name}>
      <div><strong>{label(factor.name)}</strong><Status value={factor.state} />
        <span className="factor-points">{factor.score_adjustment > 0 ? '+' : ''}{score.format(factor.score_adjustment)}</span>
      </div>
      <p>{factor.reason}</p><EvidenceLinks refs={factor.evidence_refs} source={factor.citation_source || 'gap'} showEvidence={showEvidence} />
    </li>)}</ul>
    <TextList title="Ranking limitations" values={datum.warnings} />
  </div>;
}

export function Results({ runId, progress, data, error, loading, papers, onRefresh, onAnalysis }) {
  const [selected, setSelected] = useState('');
  const [tab, setTab] = useState('overview');
  const [target, setTarget] = useState(null);
  const heading = useRef(null);
  const candidates = data?.candidates || [];
  const picked = candidates.find(({ gap }) => gap.gap_id === selected) || candidates[0];
  const run = progress || data?.run;

  useEffect(() => {
    if (target && tab === 'evidence') document.getElementById(`evidence-${target.source}-${target.ref}`)?.focus();
  }, [tab, target]);

  function showEvidence(source, ref) {
    setTarget({ source, ref });
    setTab('evidence');
  }

  return <>
    <PageHeading title="Results" actions={<>
      <button type="button" className="button button--secondary" onClick={onAnalysis}>{runId ? 'View run progress' : 'Open analysis'}</button>
      {runId && <button type="button" className="button button--secondary" onClick={onRefresh} disabled={loading}>Refresh results</button>}
    </>}>{run?.request?.question || 'Inspect ranked research gap candidates and their sources.'}</PageHeading>
    {error && <Notice kind="error">{error}{data ? ' Showing the last available results.' : ''}</Notice>}
    {run && <div className="results-summary"><Status value={run.status} /><span>{candidates.length} {candidates.length === 1 ? 'candidate' : 'candidates'}</span>
      <span>Scientific interpretation unverified</span>{run.reason && <span>{explain(run.reason)}</span>}</div>}
    {!picked ? <section className="surface empty-state">
      <h2>{loading || (runId && !data && !error) ? 'Loading results…' : 'No ranked candidates to display'}</h2>
      <p>{runId ? 'Available candidates appear here as gap generation completes. Check the run for evidence, quota, or assessment limits.'
        : 'Start or open an analysis to inspect its ranked candidates.'}</p>
    </section> : <div className="results-grid">
      <section className="surface ranked-panel" aria-labelledby="ranked-heading">
        <div className="ranked-heading"><h2 id="ranked-heading">Ranked candidates</h2><p>Advisory score out of 100</p></div>
        <ol className="ranked-list">{candidates.map(({ gap, ranking }) => <li key={gap.gap_id}>
          <button type="button" aria-pressed={picked.gap.gap_id === gap.gap_id}
            onClick={() => {
              setSelected(gap.gap_id);
              setTab('overview');
              setTarget(null);
              if (window.matchMedia('(max-width: 760px)').matches) heading.current?.focus();
            }}>
            <span className="rank-index">{ranking.rank}</span>
            <span className="rank-description"><strong>{gap.research_question}</strong><small>{label(gap.primary_category)}</small></span>
            <span className="rank-score" aria-label={`Score ${ranking.score} out of 100`}>{score.format(ranking.score)}</span>
          </button>
        </li>)}</ol>
      </section>
      <section className="surface inspector" aria-labelledby="candidate-heading">
        <header className="inspector-heading">
          <div className="candidate-meta"><span className="tag">{label(picked.gap.primary_category)}</span>
            <span>{label(picked.gap.discovery_pathway)} pathway</span></div>
          <h2 id="candidate-heading" ref={heading} tabIndex={-1}>{picked.gap.research_question}</h2>
          <div className="candidate-meta"><span>Rank {picked.ranking.rank}</span>
            <span>Advisory score <strong>{score.format(picked.ranking.score)} / 100</strong></span>
            <span>Unverified candidate</span></div>
        </header>
        <nav className="inspector-tabs" aria-label="Candidate details">{tabs.map(([id, caption]) =>
          <button key={id} type="button" aria-pressed={tab === id} onClick={() => { setTab(id); setTarget(null); }}>{caption}</button>)}
        </nav>
        {tab === 'overview' && <Overview gap={picked.gap} showEvidence={showEvidence} />}
        {tab === 'evidence' && <Evidence candidate={picked} papers={papers} target={target} />}
        {tab === 'assessments' && <Assessments candidate={picked} run={run} showEvidence={showEvidence} />}
        {tab === 'ranking' && <Ranking datum={picked.ranking} showEvidence={showEvidence} />}
      </section>
    </div>}
    {!!data?.warnings?.length && <details className="results-notes"><summary>Run notes</summary>
      <ul>{data.warnings.map((item) => <li key={item}>{item}</li>)}</ul></details>}
  </>;
}
