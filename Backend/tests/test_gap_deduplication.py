import pytest

from app.modules.research_gap_analysis.deduplication import classify_questions, normalize_question


def relation(left, right, similarity=0.97, **kwargs):
    return classify_questions(left, right, similarity, related_threshold=0.65, potential_threshold=0.86, **kwargs)


def test_exact_duplicates_ignore_presentation_without_using_embedding():
    left = "  How  does fertilizer affect seedling survival? \n"
    right = "how does fertilizer affect seedling survival."
    assert normalize_question(left) == normalize_question(right)
    assert relation(left, right, float("nan")) == "exact_duplicate"
    assert normalize_question("Does H₂O differ from H2O?") != normalize_question("Does H2O differ from H2O?")


def test_substantively_aligned_paraphrases_are_review_flags():
    left = "Does fertilizer change seedling survival in coastal plots?"
    right = "In coastal plots, how does applying fertilizer affect survival of seedlings?"
    assert relation(left, right) == "potential_semantic_duplicate"
    assert relation(right, left) == "potential_semantic_duplicate"
    assert relation(left, right, 0.85) == "related"
    assert relation(left, right, 0.64) == "distinct"


@pytest.mark.parametrize("left,right", [
    ("How does fertilizer affect seedling survival in coastal plots?",
     "How does fertilizer affect seedling growth in coastal plots?"),
    ("How does fertilizer affect survival among newly planted seedlings in coastal plots?",
     "How does fertilizer affect survival among mature plants in coastal plots?"),
    ("How does fertilizer affect seedling survival using a randomized plot design?",
     "How does fertilizer affect seedling survival using an observational plot design?"),
    ("How does fertilizer affect seedling survival in Peru?",
     "How does fertilizer affect seedling survival in Chile?"),
    ("How does fertilizer affect seedling survival during the dry season?",
     "How does fertilizer affect seedling survival during the rainy season?"),
    ("How does fertilizer affect seedling survival at 5 mM?",
     "How does fertilizer affect seedling survival at 50 mM?"),
    ("Can fertilizer increase seedling survival in coastal plots?",
     "Can fertilizer reduce seedling survival in coastal plots?"),
    ("Can fertilizer change seedling survival without supplemental water?",
     "Can fertilizer change seedling survival with supplemental water?"),
    ("Does fertilizer affect survival in Group A during the dry season?",
     "Does fertilizer affect survival in Group B during the dry season?"),
    ("Does temperature affect seedling survival at 2 nM?",
     "Does temperature affect seedling survival at 2 nm?"),
])
def test_high_cosine_with_scientific_scope_conflicts_is_only_related(left, right):
    assert relation(left, right, 0.999) == "related"


@pytest.mark.parametrize("left_scope,right_scope", [
    (["Outcome: Seedling root length in millimetres"], ["Outcome: Seedling survival at six weeks"]),
    (["Population: adults"], ["Population: children"]),
    (["Adults with diabetes"], ["Children with diabetes"]),
    (["During 2010–2015"], ["During 2016–2020"]),
])
def test_identical_wording_with_conflicting_scope_is_not_exact(left_scope, right_scope):
    question = "How does fertilizer affect seedling performance?"
    assert relation(question, question, left_scope=left_scope, right_scope=right_scope) == "related"


def test_unrelated_questions_are_distinct_and_anomalous_high_cosine_cannot_confirm_a_match():
    left = "How does fertilizer affect seedling survival in coastal plots?"
    right = "Does encrypted caching alter dashboard load times?"
    assert relation(left, right, 0.2) == "distinct"
    assert relation(left, right, 0.99) == "related"
