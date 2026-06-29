"""
Evaluation package for the Document Intelligence RAG System

Provides a RAGAS-based evaluation framework for RAG quality.

Usage:
    # Import and use evaluation functions
    from evaluation import run_rag_evaluation, evaluate_with_ragas

    # Or run CLI tool directly
    python -m evaluation.evaluate_rag --help
"""

from .evaluate_rag import (
    create_evaluation_dataset,
    run_rag_evaluation,
    evaluate_with_ragas,
    print_evaluation_report,
    load_test_dataset,
    validate_test_cases,
    DEFAULT_TEST_CASES,
)

__all__ = [
    # RAGAS evaluation
    'create_evaluation_dataset',
    'run_rag_evaluation',
    'evaluate_with_ragas',
    'print_evaluation_report',
    'load_test_dataset',
    'validate_test_cases',
    'DEFAULT_TEST_CASES',
]

__version__ = '1.0.0'
