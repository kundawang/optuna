"""Acceptance tests for resumable pruning checkpoints.

The fixed scenario is a ten-step training loop driven by one seeded random
stream and a real :class:`~optuna.pruners.ThresholdPruner`.  The independent
history table below was produced by a standalone reference implementation (pure
``random.Random`` plus the threshold rule), not by the checkpoint module:

* ``EXPECTED_DRAWS`` is the one ``random()`` draw consumed per step.
* ``EXPECTED_VALUES`` is the deterministic metric curve.
* ``EXPECTED_DECISIONS`` is the pure threshold decision for the main run
  (thresholds wide enough that no step prunes, so the run completes).

The flagship test replays the same fixed trajectory in three fixed runs:

1. normal completion on a fresh SQLite study;
2. cancellation immediately after the step-4 checkpoint is durable;
3. a brand-new ``Study`` reopened on the same SQLite file, recovery through the
   status enum and continuation from step 5.

The assembled report/decision/RNG sequence of runs 2+3 must equal run 1 and the
independent table exactly.
"""

from __future__ import annotations

from collections.abc import Sequence
import gc
import math
from pathlib import Path
import random
from typing import Any

import pytest

import optuna
from optuna.pruners import _checkpoint as checkpoint_module
from optuna.pruners import CheckpointFinalizedError
from optuna.pruners import find_pruning_checkpoint
from optuna.pruners import InvalidCheckpointStepError
from optuna.pruners import PruningCheckpoint
from optuna.pruners import recover_pruning_checkpoint
from optuna.pruners import RecoveryStatus
from optuna.pruners import UnrecoverableReason
from optuna.trial import TrialState


# ---------------------------------------------------------------------------
# Independent history table (fixed oracle)
# ---------------------------------------------------------------------------

SEED = 20261212
TOTAL_STEPS = 10
CANCEL_AFTER_STEP = 4  # steps 0..4 are committed before cancellation.

EXPECTED_DRAWS: list[float] = [
    0.27011252922052764,
    0.30419605437388664,
    0.09936388506771665,
    0.8861630049153072,
    0.6886652309186021,
    0.9457613713080435,
    0.6386443565893116,
    0.6168910164262235,
    0.786853648820697,
    0.08324845232703681,
]

EXPECTED_VALUES: list[float] = [
    0.07310337587661583,
    0.1391258816312166,
    0.1979809165520315,
    0.28658489014745925,
    0.3456599569275581,
    0.41837284113924134,
    0.4741593306976794,
    0.5385067304927867,
    0.6086056094646208,
    0.652497453569811,
]

# Main pruner: ThresholdPruner(lower=-1.0, upper=1.0, n_warmup_steps=0).
EXPECTED_DECISIONS: list[bool] = [False] * TOTAL_STEPS
EXPECTED_FINAL_VALUE = EXPECTED_VALUES[-1]

# Prune-parity variant: ThresholdPruner(upper=0.55, n_warmup_steps=2).
# The first crossing happens at step 8; the trajectory stops there.
PRUNE_UPPER = 0.55
PRUNE_WARMUP_STEPS = 2
PRUNE_AT_STEP = 8
EXPECTED_PRUNE_DECISIONS: list[bool] = [
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    False,
    True,
]
PRUNE_ROW_COUNT = PRUNE_AT_STEP + 1


def _metric(step: int, draw: float) -> float:
    """Standalone training metric used by every fixed run."""

    return 0.08 + 0.065 * step + 0.03 * (draw - 0.5)


def _independent_threshold_decisions(
    values: Sequence[float],
    *,
    upper: float,
    lower: float = -math.inf,
    warmup: int = 0,
) -> list[bool]:
    """Pure reference of :class:`optuna.pruners.ThresholdPruner`'s rule."""

    return [
        step >= warmup and (value > upper or value < lower) for step, value in enumerate(values)
    ]


class _CountingRandom(random.Random):
    """``random.Random`` that counts consumed ``random()`` draws."""

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.random_calls = 0

    def random(self) -> float:  # type: ignore[override]
        self.random_calls += 1
        return super().random()


def _make_sqlite_study(
    db_path: Path,
    name: str,
    *,
    pruner: optuna.pruners.BasePruner | None = None,
    sampler_seed: int = 123,
) -> optuna.Study:
    return optuna.create_study(
        storage=f"sqlite:///{db_path}",
        study_name=name,
        load_if_exists=True,
        pruner=pruner or optuna.pruners.ThresholdPruner(lower=-1.0, upper=1.0),
        sampler=optuna.samplers.RandomSampler(seed=sampler_seed),
    )


def _dispose_study(study: optuna.Study) -> None:
    backend: Any = getattr(study._storage, "_backend", study._storage)
    engine = getattr(backend, "engine", None)
    if engine is not None:
        engine.dispose()


def _execute_steps(
    checkpoint: PruningCheckpoint,
    steps: Sequence[int],
    *,
    rng: random.Random,
    draws_log: list[float],
) -> list[tuple[int, float, bool]]:
    """Run the fixed metric loop over ``steps`` through the checkpoint API."""

    rows: list[tuple[int, float, bool]] = []
    for step in steps:
        draw = rng.random()
        draws_log.append(draw)
        value = _metric(step, draw)
        decision = checkpoint.observe(step, value)
        rows.append((step, value, decision))
        if decision:
            # The pruner terminated the trajectory; finalize the trial as pruned.
            checkpoint.finish()
            break
    return rows


def _assert_rows_equal_table(
    rows: Sequence[tuple[int, float, bool]],
    expected_values: Sequence[float],
    expected_decisions: Sequence[bool],
    *,
    start_step: int = 0,
) -> None:
    assert len(rows) == len(expected_values) == len(expected_decisions)
    for row, offset, expected_value, expected_decision in zip(
        rows, range(len(rows)), expected_values, expected_decisions, strict=True
    ):
        actual_step, actual_value, actual_decision = row
        step = start_step + offset
        assert actual_step == step
        assert actual_value == expected_value
        assert isinstance(actual_decision, bool)
        assert actual_decision == expected_decision


# ---------------------------------------------------------------------------
# Oracle self-consistency
# ---------------------------------------------------------------------------


def test_independent_history_table_is_reproducible_from_seed() -> None:
    rng = random.Random(SEED)
    draws = [rng.random() for _ in range(TOTAL_STEPS)]
    assert draws == EXPECTED_DRAWS

    values = [_metric(step, draw) for step, draw in enumerate(draws)]
    assert values == EXPECTED_VALUES

    assert (
        _independent_threshold_decisions(values, upper=1.0, lower=-1.0, warmup=0)
        == EXPECTED_DECISIONS
    )
    assert (
        _independent_threshold_decisions(
            EXPECTED_VALUES[:PRUNE_ROW_COUNT],
            upper=PRUNE_UPPER,
            warmup=PRUNE_WARMUP_STEPS,
        )
        == EXPECTED_PRUNE_DECISIONS
    )


# ---------------------------------------------------------------------------
# Core gate 1 + 2: the fixed three runs
# ---------------------------------------------------------------------------


def test_fixed_three_runs_match_independent_history_table(tmp_path: Path) -> None:
    normal_db = tmp_path / "run_normal.db"
    lifecycle_db = tmp_path / "run_cancel_reopen.db"
    study_name = "uid39-pruning-checkpoint-gate"

    # --- Run 1: normal completion on a fresh SQLite storage -----------------
    study_normal = _make_sqlite_study(normal_db, f"{study_name}-normal")
    rng_normal = _CountingRandom(SEED)
    cp_normal = PruningCheckpoint.begin(study_normal, total_steps=TOTAL_STEPS, rng=rng_normal)
    draws_normal: list[float] = []
    rows_normal = _execute_steps(
        cp_normal, range(TOTAL_STEPS), rng=rng_normal, draws_log=draws_normal
    )
    finished_normal = cp_normal.finish(cp_normal.last_value)

    assert rng_normal.random_calls == TOTAL_STEPS
    _assert_rows_equal_table(rows_normal, EXPECTED_VALUES, EXPECTED_DECISIONS)
    assert cp_normal.status == "completed"
    assert finished_normal.state is TrialState.COMPLETE
    assert finished_normal.value == EXPECTED_FINAL_VALUE
    normal_trial = study_normal.trials[0]
    assert normal_trial.state is TrialState.COMPLETE
    assert sorted(normal_trial.intermediate_values) == list(range(TOTAL_STEPS))
    for step, value in enumerate(EXPECTED_VALUES):
        assert normal_trial.intermediate_values[step] == value
    _dispose_study(study_normal)
    del study_normal, cp_normal, rng_normal
    gc.collect()

    # --- Run 2: cancellation right after the step-4 checkpoint ---------------
    study_cancel = _make_sqlite_study(lifecycle_db, study_name)
    rng_cancel = _CountingRandom(SEED)
    cp_cancel = PruningCheckpoint.begin(study_cancel, total_steps=TOTAL_STEPS, rng=rng_cancel)
    draws_cancel: list[float] = []
    rows_cancel = _execute_steps(
        cp_cancel,
        range(CANCEL_AFTER_STEP + 1),
        rng=rng_cancel,
        draws_log=draws_cancel,
    )
    trial_id = cp_cancel.trial_id
    assert [row[0] for row in rows_cancel] == list(range(CANCEL_AFTER_STEP + 1))
    _assert_rows_equal_table(
        rows_cancel,
        EXPECTED_VALUES[: CANCEL_AFTER_STEP + 1],
        EXPECTED_DECISIONS[: CANCEL_AFTER_STEP + 1],
    )
    assert cp_cancel.status == "active"
    assert cp_cancel.next_step == CANCEL_AFTER_STEP + 1

    # Simulate process interruption: drop every in-memory handle and release the
    # database engine.  The trial stays RUNNING and the checkpoint is durable.
    _dispose_study(study_cancel)
    del study_cancel, cp_cancel, rng_cancel
    gc.collect()

    # The storage itself still exposes the committed prefix through a fresh read.
    study_probe = _make_sqlite_study(lifecycle_db, study_name)
    probe_trial = study_probe._storage.get_trial(trial_id)
    assert probe_trial.state is TrialState.RUNNING
    assert sorted(probe_trial.intermediate_values) == list(range(CANCEL_AFTER_STEP + 1))
    for step in range(CANCEL_AFTER_STEP + 1):
        assert probe_trial.intermediate_values[step] == EXPECTED_VALUES[step]
    assert checkpoint_module.CHECKPOINT_ATTR_KEY in probe_trial.system_attrs
    _dispose_study(study_probe)
    del study_probe, probe_trial
    gc.collect()

    # --- Run 3: storage reopen + recovery, continue only unfinished steps -----
    study_reopened = _make_sqlite_study(lifecycle_db, study_name)
    rng_resume = _CountingRandom(SEED)
    outcome = recover_pruning_checkpoint(study_reopened, trial_id, rng=rng_resume)
    # The recovery entry reports the state with an enum; no exception text involved.
    assert outcome.status is RecoveryStatus.RESUMABLE
    assert outcome.reason is None
    cp_resume = outcome.checkpoint
    assert cp_resume is not None
    assert cp_resume.trial_id == trial_id
    assert cp_resume.next_step == CANCEL_AFTER_STEP + 1
    assert cp_resume.reports == [
        (step, EXPECTED_VALUES[step]) for step in range(CANCEL_AFTER_STEP + 1)
    ]

    # Spy on the real report path: resume must report exactly the suffix steps.
    reported_steps: list[int] = []
    original_report = cp_resume.trial.report

    def recording_report(value: float, step: int) -> None:
        reported_steps.append(step)
        original_report(value, step)

    cp_resume.trial.report = recording_report  # type: ignore[method-assign]

    draws_resume: list[float] = []
    rows_resume = _execute_steps(
        cp_resume,
        range(cp_resume.next_step, TOTAL_STEPS),
        rng=rng_resume,
        draws_log=draws_resume,
    )
    cp_resume.trial.report = original_report  # type: ignore[method-assign]
    finished_resume = cp_resume.finish(cp_resume.last_value)

    assert reported_steps == list(range(CANCEL_AFTER_STEP + 1, TOTAL_STEPS))
    assert rng_resume.random_calls == TOTAL_STEPS - (CANCEL_AFTER_STEP + 1)
    assert [draw for draw in draws_resume] == EXPECTED_DRAWS[CANCEL_AFTER_STEP + 1 :]
    _assert_rows_equal_table(
        rows_resume,
        EXPECTED_VALUES[CANCEL_AFTER_STEP + 1 :],
        EXPECTED_DECISIONS[CANCEL_AFTER_STEP + 1 :],
        start_step=CANCEL_AFTER_STEP + 1,
    )
    assert cp_resume.status == "completed"
    assert finished_resume.state is TrialState.COMPLETE
    assert finished_resume.value == EXPECTED_FINAL_VALUE

    # The assembled trajectory (cancel prefix + reopened suffix) equals run 1 and
    # the independent history table, including the full decision sequence.
    assembled_rows = rows_cancel + rows_resume
    _assert_rows_equal_table(assembled_rows, EXPECTED_VALUES, EXPECTED_DECISIONS)
    assert draws_cancel + draws_resume == EXPECTED_DRAWS

    reopened_trial = study_reopened.trials[0]
    assert reopened_trial.state is TrialState.COMPLETE
    assert reopened_trial.value == EXPECTED_FINAL_VALUE
    assert [
        float(reopened_trial.intermediate_values[step]) for step in range(TOTAL_STEPS)
    ] == EXPECTED_VALUES

    # A second recovery on the finalized checkpoint reports COMPLETED.
    completed_outcome = recover_pruning_checkpoint(study_reopened, trial_id)
    assert completed_outcome.status is RecoveryStatus.COMPLETED
    assert completed_outcome.checkpoint is not None
    assert [entry["step"] for entry in completed_outcome.checkpoint.decisions] == list(
        range(TOTAL_STEPS)
    )
    assert [entry["prune"] for entry in completed_outcome.checkpoint.decisions] == (
        EXPECTED_DECISIONS
    )

    # --- Gate 2: the recovered trial must not pollute later trials --------------
    def followup_objective(trial: optuna.Trial) -> float:
        x = trial.suggest_float("x", 0.0, 1.0)
        return x * x

    study_reopened.optimize(followup_objective, n_trials=1)
    assert [trial.number for trial in study_reopened.trials] == [0, 1]
    followup_trial = study_reopened.trials[1]
    assert followup_trial.state is TrialState.COMPLETE
    assert set(followup_trial.params) == {"x"}
    assert 0.0 <= followup_trial.params["x"] <= 1.0
    assert followup_trial.value == followup_trial.params["x"] ** 2
    assert checkpoint_module.CHECKPOINT_ATTR_KEY not in followup_trial.system_attrs

    followup_recovery = recover_pruning_checkpoint(study_reopened, followup_trial._trial_id)
    assert followup_recovery.status is RecoveryStatus.UNRECOVERABLE
    assert followup_recovery.reason is UnrecoverableReason.MISSING_CHECKPOINT

    discovered = find_pruning_checkpoint(study_reopened)
    assert discovered is not None
    assert discovered._trial_id == trial_id
    assert sorted(study_reopened.trials[0].intermediate_values) == list(range(TOTAL_STEPS))


# ---------------------------------------------------------------------------
# Recovery entry: the three explicit states
# ---------------------------------------------------------------------------


def test_recovery_entry_distinguishes_completed_resumable_unrecoverable() -> None:
    study = optuna.create_study(storage=optuna.storages.InMemoryStorage())

    # Unknown trial id -> UNRECOVERABLE / TRIAL_UNAVAILABLE (no exception).
    missing_trial = recover_pruning_checkpoint(study, 999999)
    assert missing_trial.status is RecoveryStatus.UNRECOVERABLE
    assert missing_trial.reason is UnrecoverableReason.TRIAL_UNAVAILABLE
    assert missing_trial.checkpoint is None

    # A real trial without a checkpoint -> UNRECOVERABLE / MISSING_CHECKPOINT.
    bare_trial = study.ask()
    bare = recover_pruning_checkpoint(study, bare_trial._trial_id)
    assert bare.status is RecoveryStatus.UNRECOVERABLE
    assert bare.reason is UnrecoverableReason.MISSING_CHECKPOINT

    # A started checkpoint is RESUMABLE.
    checkpoint = PruningCheckpoint.begin(study, total_steps=3)
    assert checkpoint.next_step == 0
    first = recover_pruning_checkpoint(study, checkpoint.trial_id)
    assert first.status is RecoveryStatus.RESUMABLE
    assert first.checkpoint is not None
    assert first.checkpoint.next_step == 0

    checkpoint.observe(0, 0.1)
    resumed = recover_pruning_checkpoint(study, checkpoint.trial_id)
    assert resumed.status is RecoveryStatus.RESUMABLE
    assert resumed.checkpoint is not None
    assert resumed.checkpoint.next_step == 1
    assert resumed.checkpoint.reports == [(0, 0.1)]

    # Drive to completion; recovery then reports COMPLETED.
    resumed.checkpoint.observe(1, 0.2)
    resumed.checkpoint.observe(2, 0.3)
    resumed.checkpoint.finish(0.3)
    done = recover_pruning_checkpoint(study, checkpoint.trial_id)
    assert done.status is RecoveryStatus.COMPLETED
    assert done.checkpoint is not None
    assert done.checkpoint.status == "completed"

    # Discovery without an explicit id finds the completed checkpoint trial.
    discovered = recover_pruning_checkpoint(study)
    assert discovered.status is RecoveryStatus.COMPLETED
    assert discovered.trial_id == checkpoint.trial_id


@pytest.mark.parametrize(
    "tamper,expected_reason",
    [
        ("bad_checksum", UnrecoverableReason.CHECKSUM_MISMATCH),
        ("tampered_report_kept_checksum", UnrecoverableReason.CHECKSUM_MISMATCH),
        ("tampered_report_recomputed_checksum", UnrecoverableReason.REPORT_HISTORY_MISMATCH),
        ("unsupported_version", UnrecoverableReason.UNSUPPORTED_VERSION),
        ("not_a_document", UnrecoverableReason.INVALID_PAYLOAD),
        ("step_out_of_range", UnrecoverableReason.STEP_HISTORY_MISMATCH),
    ],
)
def test_corrupt_checkpoints_are_unrecoverable_with_stable_reason(
    tamper: str, expected_reason: UnrecoverableReason
) -> None:
    study = optuna.create_study(storage=optuna.storages.InMemoryStorage())
    checkpoint = PruningCheckpoint.begin(study, total_steps=4)
    checkpoint.observe(0, 0.10)
    checkpoint.observe(1, 0.20)
    trial_id = checkpoint.trial_id
    storage = study._storage
    key = checkpoint_module.CHECKPOINT_ATTR_KEY

    document = dict(storage.get_trial(trial_id).system_attrs[key])

    if tamper == "bad_checksum":
        document["checksum"] = "0" * 64
    elif tamper == "tampered_report_kept_checksum":
        document["reports"][1][1] = 999.0
    elif tamper == "tampered_report_recomputed_checksum":
        document["reports"][1][1] = 999.0
        payload = {k: v for k, v in document.items() if k != "checksum"}
        document["checksum"] = checkpoint_module._checksum(payload)
    elif tamper == "unsupported_version":
        document["version"] = checkpoint_module.CHECKPOINT_VERSION + 99
    elif tamper == "not_a_document":
        storage.set_trial_system_attr(trial_id, key, "a plain string is not a document")
        outcome = recover_pruning_checkpoint(study, trial_id)
        assert outcome.status is RecoveryStatus.UNRECOVERABLE
        assert outcome.reason is expected_reason
        return
    elif tamper == "step_out_of_range":
        document["next_step"] = 99
        payload = {k: v for k, v in document.items() if k != "checksum"}
        document["checksum"] = checkpoint_module._checksum(payload)
    else:  # pragma: no cover
        raise AssertionError(tamper)

    storage.set_trial_system_attr(trial_id, key, document)
    outcome = recover_pruning_checkpoint(study, trial_id)
    assert outcome.status is RecoveryStatus.UNRECOVERABLE
    assert outcome.reason is expected_reason
    assert outcome.checkpoint is None
    assert outcome.detail


def test_illegal_steps_raise_deterministic_errors_without_side_effects() -> None:
    study = optuna.create_study(
        storage=optuna.storages.InMemoryStorage(),
        pruner=optuna.pruners.NopPruner(),
    )
    checkpoint = PruningCheckpoint.begin(study, total_steps=4)
    trial_id = checkpoint.trial_id

    illegal_cases = [
        (1, "step_gap", 0, 1),
        (-1, "step_negative", 0, -1),
        (4, "step_gap", 0, 4),  # expected next is 0; 4 is a gap before range check
        (None, "step_not_integer", 0, None),
        (1.5, "step_gap", 0, 1),
    ]
    for bad_step, code, expected, actual in illegal_cases:
        with pytest.raises(InvalidCheckpointStepError) as exc_info:
            checkpoint.observe(bad_step, 0.1)  # type: ignore[arg-type]
        error = exc_info.value
        assert error.code == code
        assert error.expected_step == expected
        assert error.actual_step == actual
        assert isinstance(error, optuna.pruners.PruningCheckpointError)

    # No report leaked for any rejected step.
    assert study._storage.get_trial(trial_id).intermediate_values == {}

    # The legal first step is stored exactly once.
    assert checkpoint.observe(0, 0.1) is False
    with pytest.raises(InvalidCheckpointStepError) as duplicate_info:
        checkpoint.observe(0, 0.2)
    assert duplicate_info.value.code == "step_replayed"
    assert study._storage.get_trial(trial_id).intermediate_values == {0: 0.1}

    checkpoint.observe(1, 0.2)
    checkpoint.observe(2, 0.3)
    assert checkpoint.observe(3, 0.4) is False
    assert checkpoint.status == "completed"

    with pytest.raises(CheckpointFinalizedError) as finalized_info:
        checkpoint.observe(4, 0.5)
    assert finalized_info.value.code == "checkpoint_finalized"


# ---------------------------------------------------------------------------
# Pruning decision parity across cancel + reopen (the opening scenario)
# ---------------------------------------------------------------------------


def test_prune_decision_sequence_reproduced_after_reopen(tmp_path: Path) -> None:
    normal_db = tmp_path / "prune_normal.db"
    resume_db = tmp_path / "prune_cancel_reopen.db"

    def make_pruner() -> optuna.pruners.ThresholdPruner:
        return optuna.pruners.ThresholdPruner(upper=PRUNE_UPPER, n_warmup_steps=PRUNE_WARMUP_STEPS)

    # Normal uninterrupted run: the pruner fires at step 8.
    study_normal = _make_sqlite_study(normal_db, "uid39-prune-normal", pruner=make_pruner())
    rng_normal = random.Random(SEED)
    cp_normal = PruningCheckpoint.begin(study_normal, total_steps=TOTAL_STEPS, rng=rng_normal)
    draws_normal: list[float] = []
    rows_normal = _execute_steps(
        cp_normal, range(TOTAL_STEPS), rng=rng_normal, draws_log=draws_normal
    )
    assert [row[0] for row in rows_normal] == list(range(PRUNE_ROW_COUNT))
    _assert_rows_equal_table(
        rows_normal, EXPECTED_VALUES[:PRUNE_ROW_COUNT], EXPECTED_PRUNE_DECISIONS
    )
    assert rows_normal[-1][2] is True
    assert study_normal.trials[0].state is TrialState.PRUNED
    assert sorted(study_normal.trials[0].intermediate_values) == list(range(PRUNE_ROW_COUNT))
    _dispose_study(study_normal)
    del study_normal, cp_normal
    gc.collect()

    # Cancel after step 4 on a second storage.
    study_cancel = _make_sqlite_study(resume_db, "uid39-prune-resume", pruner=make_pruner())
    rng_cancel = random.Random(SEED)
    cp_cancel = PruningCheckpoint.begin(study_cancel, total_steps=TOTAL_STEPS, rng=rng_cancel)
    draws_cancel: list[float] = []
    rows_cancel = _execute_steps(
        cp_cancel,
        range(CANCEL_AFTER_STEP + 1),
        rng=rng_cancel,
        draws_log=draws_cancel,
    )
    trial_id = cp_cancel.trial_id
    _dispose_study(study_cancel)
    del study_cancel, cp_cancel, rng_cancel
    gc.collect()

    # Reopen and resume; the same pruner must fire at the same step.
    study_reopened = _make_sqlite_study(resume_db, "uid39-prune-resume", pruner=make_pruner())
    rng_resume = random.Random(SEED)
    outcome = recover_pruning_checkpoint(study_reopened, trial_id, rng=rng_resume)
    assert outcome.status is RecoveryStatus.RESUMABLE
    cp_resume = outcome.checkpoint
    assert cp_resume is not None
    draws_resume: list[float] = []
    rows_resume = _execute_steps(
        cp_resume,
        range(cp_resume.next_step, TOTAL_STEPS),
        rng=rng_resume,
        draws_log=draws_resume,
    )

    assembled = rows_cancel + rows_resume
    assert [row[0] for row in assembled] == list(range(PRUNE_ROW_COUNT))
    _assert_rows_equal_table(
        assembled, EXPECTED_VALUES[:PRUNE_ROW_COUNT], EXPECTED_PRUNE_DECISIONS
    )
    assert assembled[-1][0] == PRUNE_AT_STEP and assembled[-1][2] is True
    assert cp_resume.status == "pruned"
    assert study_reopened.trials[0].state is TrialState.PRUNED
    assert [entry["prune"] for entry in cp_resume.decisions] == EXPECTED_PRUNE_DECISIONS
    assert draws_cancel + draws_resume == EXPECTED_DRAWS[:PRUNE_ROW_COUNT]

    # Recovery now classifies the pruned trajectory as COMPLETED, not resumable.
    final_outcome = recover_pruning_checkpoint(study_reopened, trial_id)
    assert final_outcome.status is RecoveryStatus.COMPLETED


# ---------------------------------------------------------------------------
# Backend coverage: Journal file storage reopen
# ---------------------------------------------------------------------------


def test_checkpoint_survives_journal_file_reopen(tmp_path: Path) -> None:
    log_path = tmp_path / "journal.log"

    def make_journal_study() -> optuna.Study:
        storage = optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(str(log_path)))
        return optuna.create_study(
            storage=storage,
            study_name="uid39-journal",
            load_if_exists=True,
            pruner=optuna.pruners.NopPruner(),
        )

    study = make_journal_study()
    checkpoint = PruningCheckpoint.begin(study, total_steps=3)
    assert checkpoint.observe(0, 1.0) is False
    assert checkpoint.observe(1, 2.0) is False
    trial_id = checkpoint.trial_id
    del study, checkpoint
    gc.collect()

    reopened = make_journal_study()
    outcome = recover_pruning_checkpoint(reopened, trial_id)
    assert outcome.status is RecoveryStatus.RESUMABLE
    assert outcome.checkpoint is not None
    assert outcome.checkpoint.next_step == 2
    assert outcome.checkpoint.reports == [(0, 1.0), (1, 2.0)]
    assert outcome.checkpoint.observe(2, 3.0) is False
    outcome.checkpoint.finish(3.0)
    assert reopened.trials[0].state is TrialState.COMPLETE
    assert reopened.trials[0].value == 3.0


# ---------------------------------------------------------------------------
# Special numeric values (NaN/Inf are valid Optuna intermediate values)
# ---------------------------------------------------------------------------


def test_nan_and_infinite_values_survive_checkpoint_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "nan.db"
    study = _make_sqlite_study(
        db_path,
        "uid39-nan",
        pruner=optuna.pruners.NopPruner(),
    )
    checkpoint = PruningCheckpoint.begin(study, total_steps=3)
    assert checkpoint.observe(0, float("nan")) is False
    assert checkpoint.observe(1, float("inf")) is False
    assert checkpoint.observe(2, 1.0) is False
    checkpoint.finish(1.0)

    outcome = recover_pruning_checkpoint(study, checkpoint.trial_id)
    assert outcome.status is RecoveryStatus.COMPLETED
    assert outcome.checkpoint is not None
    values = [value for _, value in outcome.checkpoint.reports]
    assert math.isnan(values[0])
    assert values[1] == float("inf")
    assert values[2] == 1.0
    assert study.trials[0].state is TrialState.COMPLETE


# ---------------------------------------------------------------------------
# Compatibility: ordinary optimize / pruning-disabled paths are unchanged
# ---------------------------------------------------------------------------


def _compat_objective(trial: optuna.Trial) -> float:
    x = trial.suggest_float("x", 0.0, 1.0)
    y = trial.suggest_float("y", -1.0, 1.0)
    return (x - 0.25) ** 2 + (y + 0.5) ** 2


def test_vanilla_optimize_with_nop_pruner_matches_pinned_history() -> None:
    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=42),
        pruner=optuna.pruners.NopPruner(),
    )
    study.optimize(_compat_objective, n_trials=4)

    actual = [
        (trial.number, trial.state.name, dict(trial.params), trial.value) for trial in study.trials
    ]
    expected = [
        (
            0,
            "COMPLETE",
            {"x": 0.3745401188473625, "y": 0.9014286128198323},
            1.9795123980326348,
        ),
        (
            1,
            "COMPLETE",
            {"x": 0.7319939418114051, "y": 0.1973169683940732},
            0.718569114353197,
        ),
        (
            2,
            "COMPLETE",
            {"x": 0.15601864044243652, "y": -0.6880109593275947},
            0.044180616771570494,
        ),
        (
            3,
            "COMPLETE",
            {"x": 0.05808361216819946, "y": 0.7323522915498704},
            1.5555240704066227,
        ),
    ]
    assert actual == expected


def test_vanilla_pruning_path_unchanged_with_threshold_pruner() -> None:
    def objective(trial: optuna.Trial) -> float:
        for step, value in enumerate([0.1, 0.2, 0.8, 0.9]):
            trial.report(value, step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return 1.0

    study = optuna.create_study(
        sampler=optuna.samplers.RandomSampler(seed=7),
        pruner=optuna.pruners.ThresholdPruner(upper=0.5, n_warmup_steps=1),
    )
    study.optimize(objective, n_trials=2)

    assert [trial.state for trial in study.trials] == [
        TrialState.PRUNED,
        TrialState.PRUNED,
    ]
    for trial in study.trials:
        assert trial.intermediate_values == {0: 0.1, 1: 0.2, 2: 0.8}


def test_checkpoint_api_is_exported_from_pruners_namespace() -> None:
    assert PruningCheckpoint.__name__ == "PruningCheckpoint"
    assert RecoveryStatus.COMPLETED.value == "completed"
    assert RecoveryStatus.RESUMABLE.value == "resumable"
    assert RecoveryStatus.UNRECOVERABLE.value == "unrecoverable"
    # The base error is part of the public namespace too.
    assert issubclass(InvalidCheckpointStepError, optuna.pruners.PruningCheckpointError)
    assert issubclass(CheckpointFinalizedError, optuna.pruners.PruningCheckpointError)
