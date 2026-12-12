"""Resumable checkpoints for pruning-driven training loops.

When a training loop reports intermediate values with
:meth:`optuna.trial.Trial.report` and asks :meth:`optuna.trial.Trial.should_prune`
after every step, Optuna already persists every reported value in the storage.
What is not persisted by the core API is the *checkpoint boundary*: the ordered
sequence of steps that have been committed, the pruning decisions already made,
and the position of the caller's own random stream.  A restart that only replays
the last intermediate value loses that order, so the pruner can reach a different
decision on the next step than it did on the uninterrupted trajectory.

This module adds a small, storage-backed checkpoint for that loop:

* :class:`PruningCheckpoint` records the contiguous report/decision history and
  the RNG boundary in a trial system attribute.  The document is JSON serializable
  and checksummed, so it survives storage reopen (in-memory, SQLite/RDB, cached and
  journal backends all store system attributes).
* :func:`recover_pruning_checkpoint` is the single recovery entry point.  It returns
  a :class:`RecoveryOutcome` whose :attr:`~RecoveryOutcome.status` is one of
  :class:`RecoveryStatus.COMPLETED`, :class:`RecoveryStatus.RESUMABLE` or
  :class:`RecoveryStatus.UNRECOVERABLE`.  Callers branch on that enum instead of
  matching exception text.
* A resumed checkpoint only advances ``next_step``: completed steps are never
  reported again and the attached random generator is restored to the boundary
  state, so the remaining stochastic sequence is identical to the uninterrupted
  run.

The module is purely additive: it never monkeypatches ``Trial.report``,
``Trial.should_prune`` or any pruner, and ordinary ``Study.optimize`` runs keep
their original behavior.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import dataclasses
import enum
import hashlib
import json
import math
import random
from typing import Any
from typing import TYPE_CHECKING

from optuna import logging


if TYPE_CHECKING:
    from optuna.study import Study
    from optuna.trial import FrozenTrial
    from optuna.trial import Trial
    from optuna.trial._state import TrialState


_logger = logging.get_logger(__name__)

#: System-attribute key under which the checkpoint document is stored.
CHECKPOINT_ATTR_KEY = "optuna.pruning_checkpoint.v1"

#: Identifier of the checkpoint document format.
CHECKPOINT_FORMAT = "optuna.pruning-checkpoint"

#: Checkpoint document schema version understood by this implementation.
CHECKPOINT_VERSION = 1

#: Document status: the run has a committed prefix and more steps may follow.
_DOC_STATUS_ACTIVE = "active"
#: Document status: every planned step was committed and no prune fired.
_DOC_STATUS_COMPLETED = "completed"
#: Document status: a pruning decision stopped the trajectory at the last step.
_DOC_STATUS_PRUNED = "pruned"


class RecoveryStatus(str, enum.Enum):
    """Lifecycle state reported by :func:`recover_pruning_checkpoint`.

    Attributes:
        COMPLETED:
            The checkpoint already covers the whole planned trajectory (all steps
            committed, or a pruning decision finalized it).  The run must not be
            continued.
        RESUMABLE:
            A valid, durable checkpoint with a committed prefix exists and at least
            one step remains.  The returned :class:`PruningCheckpoint` continues at
            ``next_step``.
        UNRECOVERABLE:
            No usable checkpoint exists (missing, corrupt, unsupported or
            inconsistent).  The :attr:`RecoveryOutcome.reason` carries a stable
            machine-readable code.
    """

    COMPLETED = "completed"
    RESUMABLE = "resumable"
    UNRECOVERABLE = "unrecoverable"


class UnrecoverableReason(str, enum.Enum):
    """Stable machine-readable reasons for :attr:`RecoveryStatus.UNRECOVERABLE`."""

    MISSING_CHECKPOINT = "missing_checkpoint"
    TRIAL_UNAVAILABLE = "trial_unavailable"
    INVALID_PAYLOAD = "invalid_payload"
    UNSUPPORTED_VERSION = "unsupported_version"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    STEP_HISTORY_MISMATCH = "step_history_mismatch"
    REPORT_HISTORY_MISMATCH = "report_history_mismatch"
    DECISION_HISTORY_MISMATCH = "decision_history_mismatch"


class PruningCheckpointError(Exception):
    """Base class for checkpoint usage errors.

    The exception type (and the stable :attr:`code`) is part of the contract;
    callers should not parse the human-readable message.
    """

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code: str = code or type(self).__name__


class InvalidCheckpointStepError(PruningCheckpointError):
    """A step violates the contiguous checkpoint protocol.

    Raised for negative/non-integer steps, gaps, replayed (duplicate) steps and
    steps beyond ``total_steps`` when driving a live :class:`PruningCheckpoint`.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_step",
        expected_step: int | None = None,
        actual_step: int | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.expected_step = expected_step
        self.actual_step = actual_step


class CheckpointFinalizedError(PruningCheckpointError):
    """The checkpoint is already completed or pruned and cannot accept more steps."""

    def __init__(self, message: str, *, code: str = "checkpoint_finalized") -> None:
        super().__init__(message, code=code)


@dataclasses.dataclass(frozen=True)
class RecoveryOutcome:
    """Result of :func:`recover_pruning_checkpoint`.

    The three :attr:`status` values are the only branch conditions a caller needs.

    Attributes:
        status:
            One of :class:`RecoveryStatus`.
        trial_id:
            ID of the trial that owns the checkpoint (``-1`` when even the trial
            could not be identified).
        checkpoint:
            The live handle for ``COMPLETED``/``RESUMABLE`` outcomes; ``None`` for
            ``UNRECOVERABLE``.
        reason:
            Stable reason code for an ``UNRECOVERABLE`` outcome.
        detail:
            Human-readable explanation for logs and diagnostics.
    """

    status: RecoveryStatus
    trial_id: int
    checkpoint: PruningCheckpoint | None = None
    reason: UnrecoverableReason | None = None
    detail: str | None = None

    @property
    def is_completed(self) -> bool:
        return self.status is RecoveryStatus.COMPLETED

    @property
    def is_resumable(self) -> bool:
        return self.status is RecoveryStatus.RESUMABLE

    @property
    def is_unrecoverable(self) -> bool:
        return self.status is RecoveryStatus.UNRECOVERABLE


def _canonical_json(payload: dict[str, Any]) -> bytes:
    # NaN/Infinity are valid Optuna intermediate values (and are handled by the
    # pruners), so the canonical encoding keeps Python's default non-standard
    # JSON tokens; json.loads round-trips them and the encoding stays deterministic.
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=True,
    ).encode("utf-8")


def _checksum(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def _serialize_rng_state(rng: random.Random) -> dict[str, Any]:
    version, internal_state, gauss_next = rng.getstate()
    return {
        "version": int(version),
        "internal": [int(value) for value in internal_state],
        "gauss_next": gauss_next,
    }


def _restore_rng_state(rng: random.Random, state: Mapping[str, Any] | None) -> None:
    if state is None:
        return
    rng.setstate(
        (
            int(state["version"]),
            tuple(int(value) for value in state["internal"]),
            state.get("gauss_next"),
        )
    )


class PruningCheckpoint:
    """Durable, order-preserving checkpoint of a pruning-driven step loop.

    Instances are created with :meth:`begin` for a new run or obtained from
    :func:`recover_pruning_checkpoint` after a cancellation or storage reopen.
    Driving the loop looks like the ordinary Optuna loop, with one extra call that
    persists the boundary::

        checkpoint = PruningCheckpoint.begin(study, total_steps=10, seed=7)
        for step in range(checkpoint.next_step, checkpoint.total_steps):
            value = train_one_step(step, checkpoint.rng)
            pruned = checkpoint.observe(step, value)
            if pruned:
                study.tell(checkpoint.trial, state=TrialState.PRUNED)
                break
        else:
            study.tell(checkpoint.trial, checkpoint.last_value)

    After a restart, ``recover_pruning_checkpoint`` returns a ``RESUMABLE``
    outcome whose ``checkpoint.next_step`` is the first step not yet committed.
    """

    def __init__(
        self,
        study: Study,
        trial: Trial,
        record: dict[str, Any],
        *,
        rng: random.Random | None = None,
    ) -> None:
        self._study = study
        self._trial = trial
        self._record = record
        self._rng = rng
        if rng is not None and record.get("rng") is not None:
            _restore_rng_state(rng, record["rng"])

    # ------------------------------------------------------------------ properties

    @property
    def trial(self) -> Trial:
        """The bound :class:`~optuna.trial.Trial`."""

        return self._trial

    @property
    def trial_id(self) -> int:
        return int(self._record["trial_id"])

    @property
    def trial_number(self) -> int:
        return int(self._record["trial_number"])

    @property
    def total_steps(self) -> int:
        return int(self._record["total_steps"])

    @property
    def next_step(self) -> int:
        """First step that has not been committed yet."""

        return int(self._record["next_step"])

    @property
    def status(self) -> str:
        """Document status: ``active``, ``completed`` or ``pruned``."""

        return str(self._record["status"])

    @property
    def is_finalized(self) -> bool:
        return self._record["status"] != _DOC_STATUS_ACTIVE

    @property
    def reports(self) -> list[tuple[int, float]]:
        """Committed ``(step, value)`` pairs in report order."""

        return [(int(step), float(value)) for step, value in self._record["reports"]]

    @property
    def decisions(self) -> list[dict[str, Any]]:
        """Committed pruning decisions as ``[{"step": int, "prune": bool}, ...]``."""

        return [dict(entry) for entry in self._record["decisions"]]

    @property
    def last_value(self) -> float | None:
        if not self._record["reports"]:
            return None
        return float(self._record["reports"][-1][1])

    @property
    def rng(self) -> random.Random | None:
        """The caller-owned random generator attached to this checkpoint, if any."""

        return self._rng

    def attach_rng(self, rng: random.Random) -> None:
        """Attach a random generator and restore it to the checkpoint boundary."""

        self._rng = rng
        if self._record.get("rng") is not None:
            _restore_rng_state(rng, self._record["rng"])

    def record_snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe deep copy of the durable record (without checksum)."""

        return json.loads(json.dumps(self._record, ensure_ascii=False))

    # ------------------------------------------------------------------ lifecycle

    @classmethod
    def begin(
        cls,
        study: Study,
        *,
        total_steps: int,
        trial: Trial | None = None,
        seed: int | None = None,
        rng: random.Random | None = None,
    ) -> PruningCheckpoint:
        """Start a new checkpointed run.

        A new RUNNING trial is created with :meth:`~optuna.study.Study.ask` when
        ``trial`` is not given.  An initial checkpoint document is persisted
        immediately, so a process killed before the first report still leaves a
        ``RESUMABLE`` boundary at step zero.

        Args:
            study:
                The study owning the run.  Its configured pruner is used by
                :meth:`observe` through the real ``Trial.should_prune`` path.
            total_steps:
                Number of contiguous steps the training loop will execute
                (``steps 0 .. total_steps - 1``).  Must be a positive integer.
            trial:
                An existing trial to bind to.  When omitted, ``study.ask()`` is
                called.
            seed:
                Seed for a private :class:`random.Random` used to checkpoint the
                stochastic stream.  Ignored when ``rng`` is provided.
            rng:
                Caller-owned random generator whose state is snapshotted after
                every committed step and restored on recovery.

        Returns:
            A live :class:`PruningCheckpoint` at ``next_step == 0``.
        """

        if isinstance(total_steps, bool) or not isinstance(total_steps, int):
            raise PruningCheckpointError(
                f"`total_steps` must be a positive integer but got {total_steps!r}.",
                code="invalid_total_steps",
            )
        if total_steps <= 0:
            raise PruningCheckpointError(
                f"`total_steps` must be positive but got {total_steps}.",
                code="invalid_total_steps",
            )

        if trial is None:
            trial = study.ask()

        if rng is None and seed is not None:
            rng = random.Random(seed)

        record: dict[str, Any] = {
            "format": CHECKPOINT_FORMAT,
            "version": CHECKPOINT_VERSION,
            "trial_id": trial._trial_id,
            "trial_number": trial.number,
            "study_name": study.study_name,
            "total_steps": total_steps,
            "next_step": 0,
            "status": _DOC_STATUS_ACTIVE,
            "reports": [],
            "decisions": [],
            "rng": _serialize_rng_state(rng) if rng is not None else None,
        }
        checkpoint = cls(study, trial, record, rng=rng)
        checkpoint._persist()
        return checkpoint

    @classmethod
    def _from_record(
        cls,
        study: Study,
        trial_id: int,
        record: dict[str, Any],
        *,
        rng: random.Random | None,
    ) -> PruningCheckpoint:
        import optuna

        trial = optuna.Trial(study, trial_id)
        return cls(study, trial, record, rng=rng)

    def observe(self, step: int, value: float) -> bool:
        """Report one step, evaluate the pruner and persist the checkpoint.

        ``step`` must equal :attr:`next_step` exactly: the protocol is contiguous
        and a resumed run only ever observes its first unfinished step.  The real
        :meth:`optuna.trial.Trial.report` and :meth:`optuna.trial.Trial.should_prune`
        are used, so the pruner sees the complete persisted report history and its
        decision is computed by the same code path as an uninterrupted run.

        Args:
            step:
                Zero-based training step.
            value:
                Intermediate metric value for the step.

        Returns:
            The pruning decision for this step.  When it is ``True`` the checkpoint
            is finalized with status ``pruned``; when the last planned step is
            committed without pruning it is finalized with status ``completed``.

        Raises:
            InvalidCheckpointStepError:
                If ``step`` is negative, non-integer-like, a replay/gap or outside
                ``[0, total_steps)``.
            CheckpointFinalizedError:
                If the checkpoint is already completed or pruned.
        """

        if self._record["status"] != _DOC_STATUS_ACTIVE:
            raise CheckpointFinalizedError(
                f"Checkpoint for trial {self.trial_id} is already "
                f"{self._record['status']}; no further step can be observed."
            )

        try:
            step_int = int(step)
        except (TypeError, ValueError):
            raise InvalidCheckpointStepError(
                f"`step` must be an integer but got {step!r} of type {type(step).__name__}.",
                code="step_not_integer",
                expected_step=self.next_step,
                actual_step=None,
            ) from None

        expected = self.next_step
        if step_int < 0:
            raise InvalidCheckpointStepError(
                f"`step={step_int}` must be non-negative.",
                code="step_negative",
                expected_step=expected,
                actual_step=step_int,
            )
        if step_int != expected:
            if step_int < expected:
                code = "step_replayed"
                reason = "already committed (replaying a completed report is not allowed)"
            else:
                code = "step_gap"
                reason = "skips uncommitted steps"
            raise InvalidCheckpointStepError(
                f"Expected the next step {expected} but got {step_int}; {reason}.",
                code=code,
                expected_step=expected,
                actual_step=step_int,
            )
        if step_int >= self.total_steps:
            raise InvalidCheckpointStepError(
                f"Step {step_int} is outside the planned range [0, {self.total_steps}).",
                code="step_out_of_range",
                expected_step=expected,
                actual_step=step_int,
            )

        # Real Optuna reporting: validates ``value`` and persists the intermediate
        # value in the storage that backs the study (durable across reopen).
        self._trial.report(value, step_int)
        decision = bool(self._trial.should_prune())

        recorded_value = float(value)
        self._record["reports"].append([step_int, recorded_value])
        self._record["decisions"].append({"step": step_int, "prune": decision})
        self._record["next_step"] = step_int + 1

        if self._rng is not None:
            # Snapshot after the caller's step drew its random numbers, i.e. at the
            # exact boundary the resumed run must restart from.
            self._record["rng"] = _serialize_rng_state(self._rng)

        if decision:
            self._record["status"] = _DOC_STATUS_PRUNED
        elif step_int + 1 >= self.total_steps:
            self._record["status"] = _DOC_STATUS_COMPLETED

        self._persist()
        return decision

    def finish(
        self,
        value: float | Sequence[float] | None = None,
        *,
        state: TrialState | None = None,
    ) -> FrozenTrial:
        """Finish the owning trial through ``Study.tell`` after checkpointing.

        The checkpoint document is already durable; this only transitions the
        Optuna trial state.  When ``state`` is omitted, ``COMPLETE`` is used for a
        ``completed`` checkpoint and ``PRUNED`` for a ``pruned`` one.
        """

        from optuna.trial._state import TrialState

        if state is None:
            state = (
                TrialState.COMPLETE
                if self._record["status"] == _DOC_STATUS_COMPLETED
                else TrialState.PRUNED
            )
        return self._study.tell(self._trial, values=value, state=state)

    def _persist(self) -> None:
        document = dict(self._record)
        document["checksum"] = _checksum(self._record)
        self._trial.storage.set_trial_system_attr(self.trial_id, CHECKPOINT_ATTR_KEY, document)


def find_pruning_checkpoint(study: Study) -> FrozenTrial | None:
    """Return the most recent trial carrying a pruning checkpoint document.

    Trials are ordered by number; a finished checkpoint trial is returned as well
    so callers can inspect a completed run.  Returns ``None`` when the study has
    no checkpoint at all.
    """

    candidates = [
        trial
        for trial in study.get_trials(deepcopy=False)
        if CHECKPOINT_ATTR_KEY in trial.system_attrs
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda trial: trial.number)


def _validate_document(
    study: Study, trial_id: int, document: Any
) -> tuple[UnrecoverableReason | None, str | None, FrozenTrial | None]:
    if not isinstance(document, dict):
        return (
            UnrecoverableReason.INVALID_PAYLOAD,
            "Checkpoint document is not a JSON object.",
            None,
        )

    if document.get("format") != CHECKPOINT_FORMAT:
        return (
            UnrecoverableReason.INVALID_PAYLOAD,
            f"Unexpected checkpoint format {document.get('format')!r}.",
            None,
        )

    version = document.get("version")
    if version != CHECKPOINT_VERSION:
        return (
            UnrecoverableReason.UNSUPPORTED_VERSION,
            f"Checkpoint schema version {version!r} is unsupported "
            f"(expected {CHECKPOINT_VERSION}).",
            None,
        )

    stored_checksum = document.get("checksum")
    payload = {key: value for key, value in document.items() if key != "checksum"}
    if not isinstance(stored_checksum, str) or _checksum(payload) != stored_checksum:
        return (
            UnrecoverableReason.CHECKSUM_MISMATCH,
            "Checkpoint checksum does not match the document contents.",
            None,
        )

    try:
        frozen_trial = study._storage.get_trial(trial_id)
    except KeyError:
        return (
            UnrecoverableReason.TRIAL_UNAVAILABLE,
            f"Trial {trial_id} does not exist in the reopened storage.",
            None,
        )

    if int(document.get("trial_id", -1)) != trial_id:
        return (
            UnrecoverableReason.STEP_HISTORY_MISMATCH,
            f"Checkpoint is bound to trial {document.get('trial_id')} but was loaded "
            f"for trial {trial_id}.",
            frozen_trial,
        )

    total_steps = document.get("total_steps")
    next_step = document.get("next_step")
    reports = document.get("reports")
    decisions = document.get("decisions")
    status = document.get("status")

    if (
        not isinstance(total_steps, int)
        or isinstance(total_steps, bool)
        or total_steps <= 0
        or not isinstance(next_step, int)
        or isinstance(next_step, bool)
        or not isinstance(reports, list)
        or not isinstance(decisions, list)
        or status not in (_DOC_STATUS_ACTIVE, _DOC_STATUS_COMPLETED, _DOC_STATUS_PRUNED)
    ):
        return (
            UnrecoverableReason.STEP_HISTORY_MISMATCH,
            "Checkpoint document has invalid header fields.",
            frozen_trial,
        )

    if next_step not in range(0, total_steps + 1):
        return (
            UnrecoverableReason.STEP_HISTORY_MISMATCH,
            f"`next_step={next_step}` is outside [0, {total_steps}].",
            frozen_trial,
        )

    expected_steps = list(range(len(reports)))
    report_steps: list[int] = []
    report_values: list[float] = []
    for entry in reports:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], int)
            or isinstance(entry[0], bool)
        ):
            return (
                UnrecoverableReason.STEP_HISTORY_MISMATCH,
                "Report history contains a malformed entry.",
                frozen_trial,
            )
        step, value = entry
        try:
            value_float = float(value)
        except (TypeError, ValueError):
            return (
                UnrecoverableReason.REPORT_HISTORY_MISMATCH,
                f"Report at step {step} is not numeric.",
                frozen_trial,
            )
        report_steps.append(step)
        report_values.append(value_float)

    if report_steps != expected_steps or len(reports) != next_step:
        return (
            UnrecoverableReason.STEP_HISTORY_MISMATCH,
            "Report steps must be contiguous from zero and match `next_step`.",
            frozen_trial,
        )

    decision_steps: list[int] = []
    for entry in decisions:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("step"), int)
            or isinstance(entry.get("step"), bool)
            or not isinstance(entry.get("prune"), bool)
        ):
            return (
                UnrecoverableReason.DECISION_HISTORY_MISMATCH,
                "Decision history contains a malformed entry.",
                frozen_trial,
            )
        decision_steps.append(int(entry["step"]))

    if decision_steps != report_steps:
        return (
            UnrecoverableReason.DECISION_HISTORY_MISMATCH,
            "Decision history and report history do not align step by step.",
            frozen_trial,
        )

    # Cross-check the ordered log against Optuna's own persisted intermediate
    # values.  A naive restart that only kept the last value would diverge here.
    stored_values = frozen_trial.intermediate_values
    if set(stored_values) != set(report_steps):
        return (
            UnrecoverableReason.REPORT_HISTORY_MISMATCH,
            "Storage intermediate-value steps do not match the checkpoint history.",
            frozen_trial,
        )
    for step, expected_value in zip(report_steps, report_values, strict=True):
        stored_value = float(stored_values[step])
        values_match = (
            stored_value == expected_value
            or (math.isnan(stored_value) and math.isnan(expected_value))
            or math.isclose(stored_value, expected_value, rel_tol=0.0, abs_tol=1e-12)
        )
        if not values_match:
            return (
                UnrecoverableReason.REPORT_HISTORY_MISMATCH,
                f"Stored value at step {step} ({stored_value!r}) does not match the "
                f"checkpoint ({expected_value!r}).",
                frozen_trial,
            )

    if status == _DOC_STATUS_ACTIVE and next_step >= total_steps:
        return (
            UnrecoverableReason.STEP_HISTORY_MISMATCH,
            "An active checkpoint has committed every step but was not finalized.",
            frozen_trial,
        )

    return None, None, frozen_trial


def recover_pruning_checkpoint(
    study: Study,
    trial_id: int | None = None,
    *,
    rng: random.Random | None = None,
) -> RecoveryOutcome:
    """Recover a pruning checkpoint without raising on unusable state.

    This is the entry point callers use after cancellation or reopening the
    storage.  It never asks the caller to inspect exception text: the returned
    :class:`RecoveryOutcome.status` distinguishes the three states.

    Args:
        study:
            A study bound to the reopened (or current) storage.
        trial_id:
            ID of the checkpointed trial.  When ``None``, the most recent trial
            carrying a checkpoint in the study is discovered automatically.
        rng:
            Optional random generator used by the training loop.  When the
            checkpoint recorded an RNG boundary, its state is restored before the
            handle is returned, so the resumed suffix draws the same sequence as
            the uninterrupted run.

    Returns:
        A :class:`RecoveryOutcome`.  For ``RESUMABLE`` and ``COMPLETED`` the
        checkpoint handle is available as ``outcome.checkpoint``.

    Example:

        .. code-block:: python

            outcome = recover_pruning_checkpoint(study, trial_id, rng=rng)
            if outcome.status is RecoveryStatus.COMPLETED:
                pass  # the trajectory is already finished; do not run steps
            elif outcome.status is RecoveryStatus.RESUMABLE:
                checkpoint = outcome.checkpoint
                for step in range(checkpoint.next_step, checkpoint.total_steps):
                    value = train_step(step, checkpoint.rng)
                    if checkpoint.observe(step, value):
                        checkpoint.finish(state=TrialState.PRUNED)
                        break
                else:
                    checkpoint.finish(checkpoint.last_value)
            else:  # RecoveryStatus.UNRECOVERABLE; outcome.reason is a stable code
                raise RuntimeError(f"checkpoint unusable: {outcome.reason.value}")
    """

    if trial_id is None:
        checkpoint_trial = find_pruning_checkpoint(study)
        if checkpoint_trial is None:
            return RecoveryOutcome(
                status=RecoveryStatus.UNRECOVERABLE,
                trial_id=-1,
                reason=UnrecoverableReason.MISSING_CHECKPOINT,
                detail="No trial in the study carries a pruning checkpoint.",
            )
        trial_id = checkpoint_trial._trial_id

    try:
        frozen_trial = study._storage.get_trial(trial_id)
    except KeyError:
        return RecoveryOutcome(
            status=RecoveryStatus.UNRECOVERABLE,
            trial_id=int(trial_id),
            reason=UnrecoverableReason.TRIAL_UNAVAILABLE,
            detail=f"Trial {trial_id} does not exist in the storage.",
        )

    document = frozen_trial.system_attrs.get(CHECKPOINT_ATTR_KEY)
    if document is None:
        return RecoveryOutcome(
            status=RecoveryStatus.UNRECOVERABLE,
            trial_id=int(trial_id),
            reason=UnrecoverableReason.MISSING_CHECKPOINT,
            detail=f"Trial {trial_id} has no pruning checkpoint.",
        )

    reason, detail, _ = _validate_document(study, int(trial_id), document)
    if reason is not None:
        _logger.warning(
            "Pruning checkpoint for trial %s is unrecoverable: %s (%s)",
            trial_id,
            reason.value,
            detail,
        )
        return RecoveryOutcome(
            status=RecoveryStatus.UNRECOVERABLE,
            trial_id=int(trial_id),
            reason=reason,
            detail=detail,
        )

    record = {key: value for key, value in document.items() if key != "checksum"}
    checkpoint = PruningCheckpoint._from_record(study, int(trial_id), record, rng=rng)

    if checkpoint.is_finalized or checkpoint.next_step >= checkpoint.total_steps:
        return RecoveryOutcome(
            status=RecoveryStatus.COMPLETED,
            trial_id=int(trial_id),
            checkpoint=checkpoint,
            detail="Checkpoint covers the complete trajectory.",
        )

    return RecoveryOutcome(
        status=RecoveryStatus.RESUMABLE,
        trial_id=int(trial_id),
        checkpoint=checkpoint,
        detail=(
            f"Checkpoint commits steps 0..{checkpoint.next_step - 1}; "
            f"resume at step {checkpoint.next_step}."
        ),
    )
