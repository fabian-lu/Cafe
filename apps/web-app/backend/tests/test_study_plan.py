"""The draft plan must never run a pipeline or a judge."""

from unittest.mock import AsyncMock, Mock

import cafe
import pytest
from app import runner
from app.routers import runs
from fastapi import HTTPException


@pytest.mark.asyncio
@pytest.mark.parametrize("dimensions", [0, 1, 3])
async def test_plan_counts_all_dimensions_without_execution(monkeypatch, dimensions):
    system, judge = Mock(), Mock()
    study = cafe.Study(
        name="test",
        system=system,
        factors=[cafe.Factor("model", ["a", "b"])],
        dataset=["q1", "q2", "q3"],
        replications=2,
        judge=judge if dimensions else None,
        rubric=object() if dimensions else None,
        judge_replications=3,
    )
    extras = [(str(i), object(), judge) for i in range(1, dimensions)]
    loader = AsyncMock(return_value=(study, 1, extras))
    monkeypatch.setattr(runner, "_load_study_objects", loader)
    monkeypatch.setattr(runner, "estimate_study", AsyncMock())

    plan = await runs.study_plan(1, db=AsyncMock())

    assert plan == {"configs": 2, "answers": 12, "judge_calls": 36 * dimensions}
    system.assert_not_called()
    judge.assert_not_called()
    runner.estimate_study.assert_not_awaited()


@pytest.mark.asyncio
async def test_plan_unknown_study():
    db = AsyncMock()
    db.get.return_value = None
    with pytest.raises(HTTPException) as error:
        await runs.study_plan(99, db=db)
    assert error.value.status_code == 404
