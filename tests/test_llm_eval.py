"""
Tests for LLM Evaluation Framework.

Do NOT modify this file. These tests define the specification for your implementation.
Run with: python -m pytest tests/ -v
"""

import math
import pytest
from llm_eval import (
    NGramMetrics,
    LCSHelper,
    RubricScorer,
    ModelComparator,
    EvaluationReport,
    EvaluationPipeline,
)


# ---------------------------------------------------------------------------
# TestNGramMetrics
# ---------------------------------------------------------------------------
class TestNGramMetrics:
    def setup_method(self):
        self.m = NGramMetrics()

    # -- ngrams --
    def test_ngrams_unigrams(self):
        result = self.m.ngrams(["a", "b", "c"], 1)
        assert result == [("a",), ("b",), ("c",)]

    def test_ngrams_bigrams(self):
        result = self.m.ngrams(["a", "b", "c", "d"], 2)
        assert result == [("a", "b"), ("b", "c"), ("c", "d")]

    # -- rouge_n --
    def test_rouge_n_perfect(self):
        text = "the cat sat on the mat"
        result = self.m.rouge_n(text, text)
        assert result["f1"] == pytest.approx(1.0)
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)

    def test_rouge_n_no_overlap(self):
        result = self.m.rouge_n("hello world", "goodbye moon")
        assert result["f1"] == pytest.approx(0.0)
        assert result["precision"] == pytest.approx(0.0)
        assert result["recall"] == pytest.approx(0.0)

    def test_rouge_n_partial(self):
        # reference: "the cat sat on the mat" tokens = [the, cat, sat, on, the, mat]
        # hypothesis: "the cat on a mat" tokens = [the, cat, on, a, mat]
        # unigrams ref: {the:2, cat:1, sat:1, on:1, mat:1} = 6 total
        # unigrams hyp: {the:1, cat:1, on:1, a:1, mat:1} = 5 total
        # matched (min of each): the:1, cat:1, on:1, mat:1 = 4
        # precision = 4/5 = 0.8, recall = 4/6 ≈ 0.6667
        # f1 = 2 * 0.8 * 0.6667 / (0.8 + 0.6667) ≈ 0.7273
        result = self.m.rouge_n("the cat sat on the mat", "the cat on a mat")
        assert result["precision"] == pytest.approx(0.8, abs=0.01)
        assert result["recall"] == pytest.approx(4.0 / 6.0, abs=0.01)
        assert result["f1"] == pytest.approx(
            2 * 0.8 * (4.0 / 6.0) / (0.8 + 4.0 / 6.0), abs=0.01
        )

    def test_rouge_n_empty_reference(self):
        result = self.m.rouge_n("", "some text")
        assert result["f1"] == pytest.approx(0.0)

    def test_rouge_n_empty_hypothesis(self):
        result = self.m.rouge_n("some text", "")
        assert result["f1"] == pytest.approx(0.0)

    # -- rouge_l --
    def test_rouge_l_perfect(self):
        text = "the cat sat on the mat"
        result = self.m.rouge_l(text, text)
        assert result["f1"] == pytest.approx(1.0)

    def test_rouge_l_partial(self):
        # ref tokens: [the, cat, sat, on, the, mat] (6)
        # hyp tokens: [the, cat, on, a, mat] (5)
        # LCS: [the, cat, on, mat] length = 4
        # precision = 4/5 = 0.8, recall = 4/6 ≈ 0.6667
        result = self.m.rouge_l("the cat sat on the mat", "the cat on a mat")
        assert result["precision"] == pytest.approx(4.0 / 5.0, abs=0.01)
        assert result["recall"] == pytest.approx(4.0 / 6.0, abs=0.01)

    def test_rouge_l_no_overlap(self):
        result = self.m.rouge_l("hello world", "goodbye moon")
        assert result["f1"] == pytest.approx(0.0)

    # -- bleu --
    def test_bleu_perfect(self):
        text = "the cat is on the mat and it is happy"
        score = self.m.bleu(text, text)
        assert score == pytest.approx(1.0, abs=0.01)

    def test_bleu_no_overlap(self):
        score = self.m.bleu("hello world nice day", "goodbye moon dark night")
        assert score == pytest.approx(0.0)

    def test_bleu_brevity_penalty(self):
        ref = "the cat sat on the mat by the door"
        hyp_long = "the cat sat on the mat by the door"
        hyp_short = "the cat sat"
        score_long = self.m.bleu(ref, hyp_long)
        score_short = self.m.bleu(ref, hyp_short)
        assert score_short < score_long

    def test_bleu_empty_hypothesis(self):
        score = self.m.bleu("hello world", "")
        assert score == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TestRubricScorer
# ---------------------------------------------------------------------------
class TestRubricScorer:
    def _make_rubric(self):
        return [
            {
                "criterion": "Accuracy",
                "weight": 0.6,
                "keywords": ["correct", "precise", "accurate"],
            },
            {
                "criterion": "Clarity",
                "weight": 0.4,
                "keywords": ["clear", "concise"],
            },
        ]

    def test_score_all_keywords_present(self):
        rubric = self._make_rubric()
        scorer = RubricScorer(rubric)
        response = "The answer is correct, precise, accurate, clear, and concise."
        result = scorer.score_response(response)
        assert result["total_score"] == pytest.approx(1.0)

    def test_score_no_keywords(self):
        rubric = self._make_rubric()
        scorer = RubricScorer(rubric)
        response = "This response has none of the expected terms."
        result = scorer.score_response(response)
        assert result["total_score"] == pytest.approx(0.0)

    def test_score_partial(self):
        rubric = self._make_rubric()
        scorer = RubricScorer(rubric)
        # "correct" matches 1/3 accuracy keywords -> 1/3 * 0.6 = 0.2
        # "clear" matches 1/2 clarity keywords -> 1/2 * 0.4 = 0.2
        # total = 0.4
        response = "The answer is correct and clear."
        result = scorer.score_response(response)
        assert result["total_score"] == pytest.approx(0.4, abs=0.01)

    def test_criteria_scores_structure(self):
        rubric = self._make_rubric()
        scorer = RubricScorer(rubric)
        result = scorer.score_response("correct and clear")
        criteria = result["criteria_scores"]
        assert len(criteria) == 2
        for c in criteria:
            assert "criterion" in c
            assert "score" in c
            assert "weight" in c
            assert "keywords_found" in c
            assert "keywords_total" in c

    def test_validate_rubric_valid(self):
        rubric = self._make_rubric()
        scorer = RubricScorer(rubric)
        # Should not raise
        scorer.validate_rubric()

    def test_validate_rubric_invalid(self):
        rubric = [
            {"criterion": "A", "weight": 0.5, "keywords": ["x"]},
        ]
        scorer = RubricScorer(rubric)
        with pytest.raises(ValueError):
            scorer.validate_rubric()

    def test_weighted_scoring(self):
        # Heavy weight on first criterion, light on second
        rubric = [
            {"criterion": "Heavy", "weight": 0.9, "keywords": ["alpha"]},
            {"criterion": "Light", "weight": 0.1, "keywords": ["beta"]},
        ]
        scorer = RubricScorer(rubric)
        # Only match the heavy criterion
        result_heavy = scorer.score_response("alpha is here")
        # Only match the light criterion
        result_light = scorer.score_response("beta is here")
        assert result_heavy["total_score"] > result_light["total_score"]
        assert result_heavy["total_score"] == pytest.approx(0.9)
        assert result_light["total_score"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# TestModelComparator
# ---------------------------------------------------------------------------
class TestModelComparator:
    def test_compare_returns_winner(self):
        comp = ModelComparator()
        refs = ["the cat sat on the mat"]
        a_out = ["the cat sat on the mat"]
        b_out = ["a dog ran in the park"]
        result = comp.compare(refs, a_out, b_out)
        assert "winner" in result
        assert result["winner"] == "model_a"

    def test_compare_identical_tie(self):
        comp = ModelComparator()
        refs = ["the cat sat on the mat"]
        same = ["the cat sat on the mat"]
        result = comp.compare(refs, same, same)
        assert result["winner"] == "tie"
        assert result["model_a"]["avg_rouge1_f1"] == pytest.approx(
            result["model_b"]["avg_rouge1_f1"]
        )

    def test_per_example_comparison(self):
        comp = ModelComparator()
        refs = ["the cat sat", "the dog ran"]
        a_out = ["the cat sat", "a bird flew"]
        b_out = ["a horse jumped", "the dog ran"]
        result = comp.per_example_comparison(refs, a_out, b_out)
        assert len(result) == 2
        for item in result:
            assert "reference" in item
            assert "model_a" in item
            assert "model_b" in item
            assert "model_a_rouge1" in item
            assert "model_b_rouge1" in item
            assert "better" in item

    def test_per_example_better_field(self):
        comp = ModelComparator()
        refs = ["the cat sat on the mat"]
        a_out = ["the cat sat on the mat"]  # perfect match
        b_out = ["a dog"]  # poor match
        result = comp.per_example_comparison(refs, a_out, b_out)
        assert result[0]["better"] == "model_a"


# ---------------------------------------------------------------------------
# TestEvaluationReport
# ---------------------------------------------------------------------------
class TestEvaluationReport:
    def test_add_section(self):
        report = EvaluationReport("Test Report")
        report.add_section("Introduction", "This is the intro.")
        text = report.generate_text()
        assert "Introduction" in text
        assert "This is the intro." in text

    def test_add_metric_table(self):
        report = EvaluationReport("Test Report")
        report.add_metric_table("Scores", {"ROUGE-1": 0.85, "ROUGE-L": 0.78})
        text = report.generate_text()
        assert "ROUGE-1" in text
        assert "0.85" in text
        assert "ROUGE-L" in text

    def test_generate_text(self):
        report = EvaluationReport("My Report")
        report.add_section("Summary", "All is well.")
        text = report.generate_text()
        assert isinstance(text, str)
        assert len(text) > 0
        assert "My Report" in text

    def test_generate_html(self):
        report = EvaluationReport("HTML Report")
        report.add_metric_table("Metrics", {"accuracy": 0.92})
        html = report.generate_html()
        assert "<html>" in html.lower() or "<html " in html.lower()
        assert "<table>" in html.lower() or "<table " in html.lower()

    def test_add_example(self):
        report = EvaluationReport("Example Report")
        report.add_example(
            reference="the cat sat",
            output="the cat ran",
            scores={"ROUGE-1": 0.67},
        )
        text = report.generate_text()
        assert "the cat sat" in text
        assert "the cat ran" in text


# ---------------------------------------------------------------------------
# TestEvaluationPipeline
# ---------------------------------------------------------------------------
class TestEvaluationPipeline:
    def test_evaluate_returns_scores(self):
        pipeline = EvaluationPipeline()
        refs = ["the cat sat on the mat"]
        outs = ["the cat sat on the mat"]
        result = pipeline.evaluate(refs, outs)
        assert "per_example" in result
        assert "averages" in result
        assert len(result["per_example"]) == 1

    def test_evaluate_averages(self):
        pipeline = EvaluationPipeline()
        refs = ["the cat sat on the mat", "the dog ran in the park"]
        outs = ["the cat sat on the mat", "the dog ran in the park"]
        result = pipeline.evaluate(refs, outs)
        assert "avg_rouge1_f1" in result["averages"]
        assert "avg_rougeL_f1" in result["averages"]
        assert result["averages"]["avg_rouge1_f1"] == pytest.approx(1.0)

    def test_evaluate_with_rubric(self):
        rubric = [
            {"criterion": "Content", "weight": 1.0, "keywords": ["cat", "mat"]},
        ]
        pipeline = EvaluationPipeline(rubric=rubric)
        refs = ["the cat sat on the mat"]
        outs = ["the cat sat on the mat"]
        result = pipeline.evaluate(refs, outs)
        assert "avg_rubric_score" in result["averages"]
        assert result["averages"]["avg_rubric_score"] == pytest.approx(1.0)

    def test_generate_report(self):
        pipeline = EvaluationPipeline()
        refs = ["the cat sat"]
        outs = ["the cat sat"]
        report = pipeline.generate_report(refs, outs, title="Test")
        assert isinstance(report, EvaluationReport)

    def test_generate_report_content(self):
        pipeline = EvaluationPipeline()
        refs = ["the cat sat on the mat"]
        outs = ["the cat sat on the mat"]
        report = pipeline.generate_report(refs, outs, title="Pipeline Report")
        text = report.generate_text()
        assert isinstance(text, str)
        assert len(text) > 0
