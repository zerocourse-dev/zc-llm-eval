"""
LLM Evaluation Framework

Implement the classes below to build a complete LLM evaluation pipeline.
Each method has a description of what it should do.
Run `python -m pytest tests/ -v` to check your solutions.

LCSHelper is pre-built for you. Start with NGramMetrics, then RubricScorer,
then ModelComparator, then EvaluationReport, and finally EvaluationPipeline.
"""

import math


class LCSHelper:
    """Helper for longest common subsequence. Pre-built — do not modify."""

    @staticmethod
    def lcs_length(seq_a, seq_b):
        """Compute LCS length using dynamic programming.

        Args:
            seq_a: First sequence (list or string).
            seq_b: Second sequence (list or string).

        Returns:
            int: Length of the longest common subsequence.

        Examples:
            >>> LCSHelper.lcs_length(["the", "cat", "sat"], ["the", "dog", "sat"])
            2
            >>> LCSHelper.lcs_length(["a", "b", "c"], ["x", "y", "z"])
            0
        """
        m, n = len(seq_a), len(seq_b)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq_a[i - 1] == seq_b[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        return dp[m][n]


class NGramMetrics:
    """Compute n-gram based evaluation metrics for text generation.

    Supports ROUGE-N, ROUGE-L, and BLEU scoring.
    All text comparisons are case-insensitive (lowercased before tokenizing).
    Tokenization: lowercase and split on whitespace.
    """

    def ngrams(self, tokens, n):
        """Generate n-grams from a token list.

        Args:
            tokens: List of string tokens.
            n: Size of each n-gram.

        Returns:
            List of tuples, each containing n tokens.

        Examples:
            >>> m = NGramMetrics()
            >>> m.ngrams(["a", "b", "c"], 1)
            [("a",), ("b",), ("c",)]
            >>> m.ngrams(["a", "b", "c", "d"], 2)
            [("a", "b"), ("b", "c"), ("c", "d")]
        """
        raise NotImplementedError("Implement ngrams")

    def rouge_n(self, reference, hypothesis, n=1):
        """Compute ROUGE-N score between reference and hypothesis texts.

        Tokenize both texts (lowercase, split on whitespace).
        Count matching n-grams between hypothesis and reference.
        precision = matched_ngrams / hypothesis_ngrams
        recall = matched_ngrams / reference_ngrams
        f1 = 2 * precision * recall / (precision + recall)

        If either text is empty, return all zeros.

        Args:
            reference: Reference text string.
            hypothesis: Hypothesis (model output) text string.
            n: N-gram size (default 1 for unigrams).

        Returns:
            dict with keys 'precision', 'recall', 'f1' (float values).

        Examples:
            >>> m = NGramMetrics()
            >>> m.rouge_n("the cat sat on the mat", "the cat sat on the mat")
            {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
            >>> m.rouge_n("hello world", "goodbye moon")
            {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
        """
        raise NotImplementedError("Implement rouge_n")

    def rouge_l(self, reference, hypothesis):
        """Compute ROUGE-L score using longest common subsequence.

        Tokenize both texts (lowercase, split on whitespace).
        Use LCSHelper.lcs_length to find the LCS length.
        precision = lcs_length / len(hypothesis_tokens)
        recall = lcs_length / len(reference_tokens)
        f1 = 2 * precision * recall / (precision + recall)

        If either text is empty, return all zeros.

        Args:
            reference: Reference text string.
            hypothesis: Hypothesis (model output) text string.

        Returns:
            dict with keys 'precision', 'recall', 'f1' (float values).

        Examples:
            >>> m = NGramMetrics()
            >>> m.rouge_l("the cat sat on the mat", "the cat sat on the mat")
            {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
        """
        raise NotImplementedError("Implement rouge_l")

    def bleu(self, reference, hypothesis, max_n=4):
        """Compute BLEU score with brevity penalty.

        Tokenize both texts (lowercase, split on whitespace).
        For each n from 1 to max_n, compute n-gram precision:
            precision_n = matching_ngrams / total_hypothesis_ngrams
        If any precision is 0, return 0.0.
        Take the geometric mean of all precisions.
        Apply brevity penalty: BP = exp(1 - ref_len/hyp_len) if hyp < ref, else 1.0.
        BLEU = BP * geometric_mean.

        If hypothesis is empty, return 0.0.

        Args:
            reference: Reference text string.
            hypothesis: Hypothesis (model output) text string.
            max_n: Maximum n-gram size (default 4).

        Returns:
            float: BLEU score between 0.0 and 1.0.

        Examples:
            >>> m = NGramMetrics()
            >>> m.bleu("the cat is on the mat", "the cat is on the mat")  # ~1.0
        """
        raise NotImplementedError("Implement bleu")


class RubricScorer:
    """Score model outputs against a keyword-based rubric.

    Each rubric criterion has a name, weight, and list of keywords.
    A criterion's score is the fraction of its keywords found in the response.
    The total score is the weighted sum of criterion scores.
    """

    def __init__(self, rubric):
        """Initialize with a rubric.

        Args:
            rubric: List of dicts, each with:
                'criterion' (str): Name of the criterion.
                'weight' (float): Weight for this criterion.
                'keywords' (list of str): Keywords to look for.

        Weights should sum to 1.0 (validated by validate_rubric).

        Example:
            rubric = [
                {'criterion': 'Accuracy', 'weight': 0.5, 'keywords': ['correct', 'precise']},
                {'criterion': 'Clarity', 'weight': 0.5, 'keywords': ['clear', 'concise']},
            ]
        """
        raise NotImplementedError("Implement __init__")

    def score_response(self, response):
        """Score a response against the rubric.

        For each criterion, check how many keywords appear in the response
        (case-insensitive substring match).
        criterion_score = keywords_found / total_keywords_for_criterion.
        weighted_score = sum(criterion_score * weight) across all criteria.

        Args:
            response: The model's response text string.

        Returns:
            dict with:
                'total_score' (float): Weighted total score (0.0 to 1.0).
                'criteria_scores' (list of dicts): Each with:
                    'criterion' (str): Name.
                    'score' (float): Score for this criterion.
                    'weight' (float): Weight.
                    'keywords_found' (int): Count of matched keywords.
                    'keywords_total' (int): Total keywords for criterion.

        Examples:
            >>> scorer = RubricScorer([{'criterion': 'Test', 'weight': 1.0, 'keywords': ['hello']}])
            >>> scorer.score_response("hello world")
            {'total_score': 1.0, 'criteria_scores': [...]}
        """
        raise NotImplementedError("Implement score_response")

    def validate_rubric(self):
        """Validate that rubric weights sum to approximately 1.0.

        Raises:
            ValueError: If weights do not sum to 1.0 (within tolerance of 0.01).

        Examples:
            >>> scorer = RubricScorer([{'criterion': 'A', 'weight': 0.5, 'keywords': ['x']}])
            >>> scorer.validate_rubric()  # Raises ValueError (0.5 != 1.0)
        """
        raise NotImplementedError("Implement validate_rubric")


class ModelComparator:
    """Compare two models' outputs against the same reference set."""

    def __init__(self, metrics=None):
        """Initialize with an NGramMetrics instance.

        Args:
            metrics: NGramMetrics instance. Creates a new one if None.
        """
        raise NotImplementedError("Implement __init__")

    def compare(self, references, model_a_outputs, model_b_outputs):
        """Compare two models on the same test set.

        Compute ROUGE-1 and ROUGE-L F1 for each model output against its reference.
        Average across all examples.

        Args:
            references: List of reference text strings.
            model_a_outputs: List of model A output strings.
            model_b_outputs: List of model B output strings.

        Returns:
            dict with:
                'model_a': {'avg_rouge1_f1': float, 'avg_rougeL_f1': float}
                'model_b': {'avg_rouge1_f1': float, 'avg_rougeL_f1': float}
                'winner': 'model_a', 'model_b', or 'tie'

        Winner is determined by higher avg_rouge1_f1. Tie if equal.

        Examples:
            >>> comp = ModelComparator()
            >>> refs = ["the cat sat"]
            >>> comp.compare(refs, ["the cat sat"], ["the dog ran"])
        """
        raise NotImplementedError("Implement compare")

    def per_example_comparison(self, references, model_a_outputs, model_b_outputs):
        """Compare two models per example.

        Args:
            references: List of reference text strings.
            model_a_outputs: List of model A output strings.
            model_b_outputs: List of model B output strings.

        Returns:
            List of dicts, each with:
                'reference' (str): The reference text.
                'model_a' (str): Model A's output.
                'model_b' (str): Model B's output.
                'model_a_rouge1' (float): Model A's ROUGE-1 F1.
                'model_b_rouge1' (float): Model B's ROUGE-1 F1.
                'better': 'model_a', 'model_b', or 'tie'.
        """
        raise NotImplementedError("Implement per_example_comparison")


class EvaluationReport:
    """Generate formatted evaluation reports in text and HTML."""

    def __init__(self, title="LLM Evaluation Report"):
        """Initialize with a report title.

        Args:
            title: The report title string.

        Stores sections internally as a list.
        """
        raise NotImplementedError("Implement __init__")

    def add_section(self, heading, content):
        """Add a text section to the report.

        Args:
            heading: Section heading string.
            content: Section content string.
        """
        raise NotImplementedError("Implement add_section")

    def add_metric_table(self, heading, metrics_dict):
        """Add a metrics table section.

        Args:
            heading: Table heading string.
            metrics_dict: Dict mapping metric name (str) to value (number).

        Format values to 4 decimal places if float.
        """
        raise NotImplementedError("Implement add_metric_table")

    def add_example(self, reference, output, scores):
        """Add an example section showing reference, output, and scores.

        Args:
            reference: Reference text string.
            output: Model output text string.
            scores: Dict of score name to value.
        """
        raise NotImplementedError("Implement add_example")

    def generate_text(self):
        """Generate the full report as plain text.

        Returns:
            str: The formatted text report, including title and all sections.
        """
        raise NotImplementedError("Implement generate_text")

    def generate_html(self):
        """Generate the full report as HTML.

        Returns:
            str: HTML string with <html>, <head>, <body> tags.
            Metric tables use <table> tags.
            Examples use <pre> tags.
        """
        raise NotImplementedError("Implement generate_html")


class EvaluationPipeline:
    """End-to-end evaluation pipeline combining metrics, rubric, and reporting."""

    def __init__(self, metrics=None, rubric=None):
        """Initialize the pipeline.

        Args:
            metrics: NGramMetrics instance. Creates a new one if None.
            rubric: Optional rubric (list of dicts) for RubricScorer.
                    If provided, rubric scoring is included in evaluation.
        """
        raise NotImplementedError("Implement __init__")

    def evaluate(self, references, outputs):
        """Run full evaluation on a set of reference/output pairs.

        For each pair, compute ROUGE-1, ROUGE-L scores.
        If a rubric was provided, also compute rubric scores.
        Aggregate averages across all examples.

        Args:
            references: List of reference text strings.
            outputs: List of model output text strings.

        Returns:
            dict with:
                'per_example' (list of dicts): Each with 'rouge1', 'rougeL',
                    and optionally 'rubric_score'.
                'averages': {'avg_rouge1_f1': float, 'avg_rougeL_f1': float,
                    optionally 'avg_rubric_score': float}.
        """
        raise NotImplementedError("Implement evaluate")

    def generate_report(self, references, outputs, title=None):
        """Run evaluation and generate a text report.

        Args:
            references: List of reference text strings.
            outputs: List of model output text strings.
            title: Optional report title.

        Returns:
            EvaluationReport instance with evaluation results.
        """
        raise NotImplementedError("Implement generate_report")
