"""What this package takes from scikit-learn, or our own small stand-ins where it is not installed. No other module imports scikit-learn, apart from `_patch`,
which is about nothing else."""

import re
from typing import TYPE_CHECKING

from ._np import PLAIN

OWN = PLAIN  # whether the stand-ins are used
if not PLAIN:
    try:
        import sklearn
    except ModuleNotFoundError as e:
        if (e.name or "").partition(".")[0] not in ("sklearn", "scipy", "joblib", "threadpoolctl"):
            raise
        OWN = True

if TYPE_CHECKING or not OWN:
    VERSION = tuple(int(n) for n in re.findall(r"\d+", sklearn.__version__)[:2])
    if VERSION < (1, 6):
        raise ImportError(f"this part of orge needs scikit-learn 1.6 or newer, or none at all, and {sklearn.__version__} is installed: pip install --upgrade scikit-learn")

    from scipy.linalg import LinAlgWarning
    from sklearn.base import BaseEstimator, ClassifierMixin, MetaEstimatorMixin, RegressorMixin, clone, is_classifier
    from sklearn.exceptions import ConvergenceWarning, DataConversionWarning, NotFittedError
    from sklearn.metrics import accuracy_score, get_scorer, get_scorer_names, r2_score
    from sklearn.model_selection import check_cv
    from sklearn.utils import Bunch, assert_all_finite, check_array, check_consistent_length, check_scalar, get_tags
    from sklearn.utils._param_validation import HasMethods, Hidden, Interval, Options, RealNotInt, StrOptions, validate_params
    from sklearn.utils.metadata_routing import MetadataRouter, MethodMapping, process_routing
    from sklearn.utils.metaestimators import available_if
    from sklearn.utils.multiclass import _check_partial_fit_first_call, check_classification_targets
    from sklearn.utils.validation import (
        _check_monotonic_cst, _check_n_features, _check_sample_weight, _check_y, _num_samples, check_is_fitted, column_or_1d, has_fit_parameter, validate_data
    )

    try:
        from sklearn.utils._metadata_requests import _raise_for_params, _routing_enabled
    except ImportError:  # pragma: no cover
        from sklearn.utils.metadata_routing import _raise_for_params, _routing_enabled
else:
    from ._own.learn import *  # noqa: F403

    VERSION = (1, 10)  # whose behaviour the stand-ins follow
