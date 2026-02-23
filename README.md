# LLM Evaluation Framework

A ZeroCourse project for Course 16.2: LLMs and AI Engineering (Integration Week).

## What You'll Build

Implement a complete LLM evaluation framework from scratch in plain Python. You'll build tools to measure how well language model outputs match expected references using industry-standard metrics like ROUGE and BLEU, create rubric-based scoring, compare models head-to-head, and generate evaluation reports.

No external ML libraries needed -- everything is built from first principles.

### Classes to Implement

| Class | Description |
|-------|-------------|
| `NGramMetrics` | ROUGE-N, ROUGE-L, and BLEU scoring for text generation |
| `RubricScorer` | Keyword-based rubric scoring with weighted criteria |
| `ModelComparator` | Head-to-head comparison of two models on the same test set |
| `EvaluationReport` | Generate formatted text and HTML evaluation reports |
| `EvaluationPipeline` | End-to-end pipeline combining metrics, rubric, and reporting |

### Pre-Built for You

| Class | Description |
|-------|-------------|
| `LCSHelper` | Longest common subsequence (used by ROUGE-L) |

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the tests (they will all fail initially):
   ```bash
   python -m pytest tests/ -v
   ```

3. Open `lib/llm_eval.py` and implement each class.

4. Run the tests again to check your progress.

## Suggested Implementation Order

1. **`NGramMetrics.ngrams`** -- the foundation everything else uses
2. **`NGramMetrics.rouge_n`** -- tokenize, count n-gram overlaps, compute P/R/F1
3. **`NGramMetrics.rouge_l`** -- uses the pre-built `LCSHelper`
4. **`NGramMetrics.bleu`** -- geometric mean of n-gram precisions + brevity penalty
5. **`RubricScorer`** -- keyword matching with weighted scoring
6. **`ModelComparator`** -- uses `NGramMetrics` to compare two models
7. **`EvaluationReport`** -- string formatting for text and HTML output
8. **`EvaluationPipeline`** -- ties everything together

## Key Concepts

- **ROUGE-N**: Measures n-gram overlap between reference and hypothesis. Higher recall means the hypothesis captures more of the reference content.
- **ROUGE-L**: Uses longest common subsequence instead of n-grams. Captures sentence-level structure.
- **BLEU**: Originally designed for machine translation. Uses geometric mean of n-gram precisions with a brevity penalty for short outputs.
- **Brevity Penalty**: BLEU penalizes outputs shorter than the reference: `BP = exp(1 - ref_len/hyp_len)` if hypothesis is shorter, else 1.0.
- **Rubric Scoring**: Checks for keyword presence in responses against weighted criteria.

## Running Tests

```bash
python -m pytest tests/ -v                           # Run all tests with verbose output
python -m pytest tests/ -v -k "TestNGramMetrics"     # Run only NGramMetrics tests
python -m pytest tests/ -v -k "test_rouge_n"         # Run tests matching a pattern
python -m pytest tests/ -v --tb=short                # Shorter tracebacks
```
