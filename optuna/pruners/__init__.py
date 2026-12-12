from typing import TYPE_CHECKING

from optuna.pruners._base import BasePruner
from optuna.pruners._checkpoint import CheckpointFinalizedError
from optuna.pruners._checkpoint import find_pruning_checkpoint
from optuna.pruners._checkpoint import InvalidCheckpointStepError
from optuna.pruners._checkpoint import PruningCheckpoint
from optuna.pruners._checkpoint import PruningCheckpointError
from optuna.pruners._checkpoint import recover_pruning_checkpoint
from optuna.pruners._checkpoint import RecoveryOutcome
from optuna.pruners._checkpoint import RecoveryStatus
from optuna.pruners._checkpoint import UnrecoverableReason
from optuna.pruners._hyperband import HyperbandPruner
from optuna.pruners._median import MedianPruner
from optuna.pruners._nop import NopPruner
from optuna.pruners._patient import PatientPruner
from optuna.pruners._percentile import PercentilePruner
from optuna.pruners._successive_halving import SuccessiveHalvingPruner
from optuna.pruners._threshold import ThresholdPruner
from optuna.pruners._wilcoxon import WilcoxonPruner


if TYPE_CHECKING:
    from optuna.study import Study
    from optuna.trial import FrozenTrial


__all__ = [
    "BasePruner",
    "CheckpointFinalizedError",
    "HyperbandPruner",
    "InvalidCheckpointStepError",
    "MedianPruner",
    "NopPruner",
    "PatientPruner",
    "PercentilePruner",
    "PruningCheckpoint",
    "PruningCheckpointError",
    "RecoveryOutcome",
    "RecoveryStatus",
    "SuccessiveHalvingPruner",
    "ThresholdPruner",
    "UnrecoverableReason",
    "WilcoxonPruner",
    "find_pruning_checkpoint",
    "recover_pruning_checkpoint",
]


def _filter_study(study: "Study", trial: "FrozenTrial") -> "Study":
    if isinstance(study.pruner, HyperbandPruner):
        # Create `_BracketStudy` to use trials that have the same bracket id.
        pruner: HyperbandPruner = study.pruner
        return pruner._create_bracket_study(study, pruner._get_bracket_id(study, trial))
    else:
        return study
