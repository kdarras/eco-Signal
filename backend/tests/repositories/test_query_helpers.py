"""Tests for repository query helpers."""
import pytest

from app.repositories import query_helpers
from app.repositories.query_helpers import batched_in_clause


def test_batched_in_clause_empty() -> None:
    assert list(batched_in_clause([])) == []


def test_batched_in_clause_single_batch() -> None:
    assert list(batched_in_clause([1, 2, 3], size=5)) == [[1, 2, 3]]


def test_batched_in_clause_chunks() -> None:
    assert list(batched_in_clause([1, 2, 3, 4, 5], size=2)) == [[1, 2], [3, 4], [5]]


def test_batched_in_clause_accepts_sets() -> None:
    batches = list(batched_in_clause({1, 2, 3}, size=2))
    assert sorted(len(batch) for batch in batches) == [1, 2]
    assert set().union(*batches) == {1, 2, 3}


def test_batched_in_clause_default_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(query_helpers, "IN_QUERY_BATCH_SIZE", 2)
    assert list(batched_in_clause([1, 2, 3])) == [[1, 2], [3]]
