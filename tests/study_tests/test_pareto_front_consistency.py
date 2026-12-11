"""Consistency tests for the multi-objective Pareto front.

These tests pin the behavior required for multi-objective studies whose trial
history contains duplicate objective points, equal objective coordinates,
failed/pruned trials without values and trials sitting exactly on a constraint
boundary.  The expected front is computed by a small, independent strict
partial-order implementation in this file, so the optuna vectorized front code
and the two read entries (``Study.best_trials`` and the completed-trial history
helper) are checked against the same reference list.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import optuna
from optuna.study._constrained_optimization import _is_constrained_optimization
from optuna.study._multi_objective import _get_pareto_front_trials_by_trials
from optuna.study._study_direction import StudyDirection
from optuna.trial import create_trial
from optuna.trial import FrozenTrial
from optuna.trial import TrialState


# A fixed 2D sample (both objectives minimized).  Trial numbers are the
# insertion order and are part of the fixed fixture:
#   0, 1: identical duplicate front point (both copies must stay on the front)
#   2: equal first objective, worse second -> dominated by 0/1
#   3: equal second objective, worse first -> dominated by 0/1
#   4: plainly dominated interior point
#   5, 6: trade-off front points
#   7: failed trial without objective values -> never a candidate
#   8: feasible exactly on the constraint boundary (c == 0) and a front point
#   9: constraint violation with excellent objectives -> excluded
#  10: pruned trial without objective values -> never a candidate
FIXTURE_2D_DIRECTIONS = [StudyDirection.MINIMIZE, StudyDirection.MINIMIZE]
FIXTURE_2D_ROWS: list[tuple[list[float] | None, dict[str, float], TrialState]] = [
    ([1.0, 1.0], {}, TrialState.COMPLETE),
    ([1.0, 1.0], {}, TrialState.COMPLETE),
    ([1.0, 2.0], {}, TrialState.COMPLETE),
    ([2.0, 1.0], {}, TrialState.COMPLETE),
    ([2.0, 2.0], {}, TrialState.COMPLETE),
    ([0.0, 3.0], {}, TrialState.COMPLETE),
    ([3.0, 0.0], {}, TrialState.COMPLETE),
    (None, {}, TrialState.FAIL),
    ([0.5, 2.5], {"boundary": 0.0}, TrialState.COMPLETE),
    ([0.1, 0.1], {"violation": 1.0}, TrialState.COMPLETE),
    (None, {}, TrialState.PRUNED),
]
FRONT_2D_NUMBERS = [0, 1, 5, 6, 8]

# A fixed 3D sample with mixed directions (minimize, maximize, minimize).
# After normalizing maximization to minimization the points are compared in a
# common "smaller is better" space.
#   0, 1: identical duplicate point, but it is dominated by trial 2
#   2: shares two coordinates with 0/1 and is strictly better on the maximized
#      objective -> front
#   3, 4: distinct trade-off front points
#   5: dominated interior point
#   6: failed trial without values
#   7: feasible constraint-boundary trade-off point -> front
#   8: violating trial that would dominate everyone -> excluded
FIXTURE_3D_DIRECTIONS = [
    StudyDirection.MINIMIZE,
    StudyDirection.MAXIMIZE,
    StudyDirection.MINIMIZE,
]
FIXTURE_3D_ROWS: list[tuple[list[float] | None, dict[str, float], TrialState]] = [
    ([1.0, 1.0, 1.0], {}, TrialState.COMPLETE),
    ([1.0, 1.0, 1.0], {}, TrialState.COMPLETE),
    ([1.0, 2.0, 1.0], {}, TrialState.COMPLETE),
    ([0.0, 0.0, 2.0], {}, TrialState.COMPLETE),
    ([3.0, 5.0, 0.0], {}, TrialState.COMPLETE),
    ([2.0, 1.0, 2.0], {}, TrialState.COMPLETE),
    (None, {}, TrialState.FAIL),
    ([0.5, 3.0, 1.5], {"boundary": 0.0}, TrialState.COMPLETE),
    ([0.0, 9.0, 0.0], {"violation": 0.5}, TrialState.COMPLETE),
]
FRONT_3D_NUMBERS = [2, 3, 4, 7]


def _normalize(values: Sequence[float], directions: Sequence[StudyDirection]) -> list[float]:
    return [
        -float(value) if direction is StudyDirection.MAXIMIZE else float(value)
        for value, direction in zip(values, directions)
    ]


def _independent_partial_order(
    rows: Sequence[tuple[list[float] | None, dict[str, float], TrialState]],
    directions: Sequence[StudyDirection],
    *,
    constrained: bool,
) -> list[int]:
    """Return the Pareto-front trial numbers with a brute-force partial order.

    This reference deliberately uses only plain Python loops and the strict
    domination definition (all coordinates ``<=`` and at least one ``<``);
    equal vectors, including duplicated trials, never dominate each other.
    The result is enumerated in trial-number order.
    """
    eligible: list[tuple[int, list[float]]] = []
    for number, (values, constraints, state) in enumerate(rows):
        if state is not TrialState.COMPLETE or values is None:
            continue
        if constrained and not all(value <= 0.0 for value in constraints.values()):
            continue
        eligible.append((number, _normalize(values, directions)))

    front: list[int] = []
    for number, vector in eligible:
        dominated = False
        for other_number, other_vector in eligible:
            if other_number == number:
                continue
            if all(left <= right for left, right in zip(other_vector, vector)) and any(
                left < right for left, right in zip(other_vector, vector)
            ):
                dominated = True
                break
        if not dominated:
            front.append(number)
    return front


def _build_fixture_study(
    rows: Sequence[tuple[list[float] | None, dict[str, float], TrialState]],
    directions: Sequence[StudyDirection],
    storage: str | None = None,
) -> optuna.Study:
    direction_names = [
        "minimize" if direction is StudyDirection.MINIMIZE else "maximize"
        for direction in directions
    ]
    study = optuna.create_study(directions=direction_names, storage=storage)
    trials: list[FrozenTrial] = []
    for values, constraints, state in rows:
        kwargs: dict[str, Any] = {"state": state}
        if values is not None:
            kwargs["values"] = list(values)
        if constraints:
            kwargs["constraints"] = dict(constraints)
        trials.append(create_trial(**kwargs))
    study.add_trials(trials)
    return study


def _history_front_numbers(study: optuna.Study) -> list[int]:
    # The history-filter entry: only completed trials are read from history
    # and the canonical helper resolves constraint handling itself.
    completed = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])
    return [
        trial.number for trial in _get_pareto_front_trials_by_trials(completed, study.directions)
    ]


@pytest.mark.parametrize("backend", ["inmemory", "sqlite"])
@pytest.mark.parametrize(
    ("rows", "directions", "answer"),
    [
        (FIXTURE_2D_ROWS, FIXTURE_2D_DIRECTIONS, FRONT_2D_NUMBERS),
        (FIXTURE_3D_ROWS, FIXTURE_3D_DIRECTIONS, FRONT_3D_NUMBERS),
    ],
)
def test_front_identity_and_order_match_independent_partial_order(
    tmp_path: Path,
    backend: str,
    rows: Sequence[tuple[list[float] | None, dict[str, float], TrialState]],
    directions: Sequence[StudyDirection],
    answer: list[int],
) -> None:
    storage = None
    if backend == "sqlite":
        storage = f"sqlite:///{tmp_path / 'pareto_front_consistency.db'}"

    study = _build_fixture_study(rows, directions, storage)

    # The fixed answer key and the independent brute-force list must agree.
    constrained = _is_constrained_optimization(study.get_trials(deepcopy=False))
    oracle = _independent_partial_order(rows, directions, constrained=constrained)
    assert constrained is True
    assert oracle == answer

    # Entry 1: the Pareto-front property.
    front_numbers = [trial.number for trial in study.best_trials]
    assert front_numbers == oracle == answer

    # Entry 2: the completed-trial history filter through the canonical helper,
    # using automatic constraint resolution (the default).
    assert _history_front_numbers(study) == front_numbers

    # The same identity set when constraint handling is resolved explicitly.
    explicit_numbers = [
        trial.number
        for trial in _get_pareto_front_trials_by_trials(
            study.get_trials(deepcopy=False, states=[TrialState.COMPLETE]),
            study.directions,
            consider_constraint=constrained,
        )
    ]
    assert explicit_numbers == front_numbers

    # Every reported trial is completed, carries objective values and is not
    # dominated by any other eligible trial.
    trials_by_number = {trial.number: trial for trial in study.trials}
    for number in front_numbers:
        trial = trials_by_number[number]
        assert trial.state is TrialState.COMPLETE
        assert trial.values is not None


def test_front_identity_is_stable_across_repeated_reads() -> None:
    study = _build_fixture_study(FIXTURE_2D_ROWS, FIXTURE_2D_DIRECTIONS)

    front_reads = [[trial.number for trial in study.best_trials] for _ in range(5)]
    history_reads = [_history_front_numbers(study) for _ in range(5)]

    assert all(read == FRONT_2D_NUMBERS for read in front_reads)
    assert all(read == FRONT_2D_NUMBERS for read in history_reads)

    identity_reads = [
        [(trial.number, tuple(trial.values)) for trial in study.best_trials] for _ in range(3)
    ]
    expected_identity = [
        (number, tuple(FIXTURE_2D_ROWS[number][0])) for number in FRONT_2D_NUMBERS
    ]
    assert all(read == expected_identity for read in identity_reads)


def test_failed_and_valueless_trials_are_never_front_candidates() -> None:
    study = optuna.create_study(directions=["minimize", "minimize"])
    study.add_trials(
        [
            create_trial(values=[1.0, 1.0]),
            create_trial(state=TrialState.FAIL),
            create_trial(state=TrialState.PRUNED),
            create_trial(values=[2.0, 2.0], state=TrialState.PRUNED),
        ]
    )

    assert [trial.number for trial in study.best_trials] == [0]
    assert _history_front_numbers(study) == [0]

    # A study without any completed trial yields an empty front, not an error
    # and not a candidate synthesized from missing values.
    empty_study = optuna.create_study(directions=["minimize"])
    empty_study.add_trial(create_trial(state=TrialState.FAIL))
    assert empty_study.best_trials == []
    assert _history_front_numbers(empty_study) == []


def test_constraint_boundary_is_feasible_and_strict_violation_is_excluded() -> None:
    study = optuna.create_study(directions=["minimize", "minimize"])
    study.add_trials(
        [
            create_trial(values=[0.0, 0.0], constraints={"boundary": 0.0}),
            create_trial(values=[1.0, 1.0], constraints={"ok": -0.5}),
            create_trial(values=[-1.0, -1.0], constraints={"violation": 1e-12}),
        ]
    )

    # The boundary trial (c == 0) is feasible and dominates the other feasible
    # trial; the strictly violating super-point is excluded despite its
    # excellent objectives.
    assert [trial.number for trial in study.best_trials] == [0]
    assert _history_front_numbers(study) == [0]


@pytest.mark.parametrize(
    ("direction", "values", "expected_best"),
    [
        ("minimize", [5.0, 3.0, 4.0], 3.0),
        ("maximize", [5.0, 9.0, 4.0], 9.0),
    ],
)
def test_single_objective_best_value_remains_unchanged(
    direction: str, values: list[float], expected_best: float
) -> None:
    study = optuna.create_study(direction=direction)
    for value in values:
        trial = study.ask()
        study.tell(trial, value)

    failed_trial = study.ask()
    study.tell(failed_trial, state=TrialState.FAIL)

    assert study.best_value == expected_best
    assert study.best_trial.value == expected_best
    assert study.best_trial.number == values.index(expected_best)


def test_cached_history_cannot_change_front_identity_after_add_trial() -> None:
    study = optuna.create_study(directions=["minimize", "minimize"])
    study.add_trials([create_trial(values=[1.0, 1.0]), create_trial(values=[2.0, 2.0])])

    cached = study._get_trials(deepcopy=False, use_cache=True)
    assert [trial.number for trial in cached] == [0, 1]
    assert study._thread_local.cached_all_trials is not None

    # Direct history mutation must invalidate the thread-local snapshot, just as
    # `ask` and `tell` already do.
    study.add_trial(create_trial(values=[0.0, 0.0]))
    assert study._thread_local.cached_all_trials is None

    cached_after = study._get_trials(deepcopy=False, use_cache=True)
    assert [trial.number for trial in cached_after] == [0, 1, 2]
    assert [trial.number for trial in cached_after] == [
        trial.number for trial in study.get_trials(deepcopy=False)
    ]

    # The cache-reading history path and the front entry resolve one set.
    cached_front = [
        trial.number
        for trial in _get_pareto_front_trials_by_trials(cached_after, study.directions)
    ]
    assert cached_front == [trial.number for trial in study.best_trials] == [2]


def test_each_committed_state_publishes_the_same_complete_front() -> None:
    study = optuna.create_study(directions=["minimize", "minimize"])
    observed: list[tuple[int, list[int]]] = []

    def assert_entries_agree(finished_number: int) -> None:
        all_trials = study.get_trials(deepcopy=False)
        flag = _is_constrained_optimization(all_trials)
        rows = [
            (
                tuple(trial.values) if trial.values is not None else None,
                dict(trial.constraints),
                trial.state,
            )
            for trial in all_trials
        ]
        oracle = _independent_partial_order(rows, study.directions, constrained=flag)
        front = [trial.number for trial in study.best_trials]
        history = _history_front_numbers(study)
        assert front == history == oracle
        observed.append((finished_number, front))

    # Replay the lifecycle through the public ask/tell API, including a FAIL
    # and a constraint violation. Every callback-style check after a committed
    # trial must already see the complete, consistent front.
    lifecycle_rows: list[tuple[list[float] | None, dict[str, float], TrialState]] = [
        ([1.0, 1.0], {}, TrialState.COMPLETE),
        ([1.0, 1.0], {}, TrialState.COMPLETE),
        (None, {}, TrialState.FAIL),
        ([0.5, 2.5], {"boundary": 0.0}, TrialState.COMPLETE),
        ([0.1, 0.1], {"violation": 1.0}, TrialState.COMPLETE),
        ([0.0, 3.0], {}, TrialState.COMPLETE),
    ]
    for values, constraints, state in lifecycle_rows:
        trial = study.ask()
        for key, value in constraints.items():
            trial.set_constraint(key, value)
        if state is TrialState.FAIL:
            study.tell(trial, state=TrialState.FAIL)
        else:
            assert values is not None
            study.tell(trial, values)
        assert_entries_agree(trial.number)

    assert [number for number, _ in observed] == list(range(len(lifecycle_rows)))
    assert [front for _, front in observed[-1:]] == [[0, 1, 3, 5]]
    assert [trial.number for trial in study.best_trials] == [0, 1, 3, 5]
