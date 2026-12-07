"""Factories for the RadioML 2018 hierarchical classifier."""

from functools import partial
from typing import Dict, Callable

from src.feature_extraction.hoc import extract_hoc_features
from src.feature_extraction.constellation import extract_constellation_features
from src.feature_extraction.spectral import extract_spectral_features
from src.feature_extraction.instantaneous import extract_instantaneous_features
from src.feature_extraction.envelope import extract_envelope_features
from src.feature_extraction.cyclostationary import extract_cyclostationary_features
from src.feature_extraction.trajectory import extract_trajectory_features
from src.feature_extraction.selectors import (
    extract_amplitude_domain_features,
    extract_phase_domain_features,
    extract_cross_domain_features,
)
from src.feature_extraction.psk_trimmed import extract_psk_trimmed_features


def create_radioml2018_feature_modules() -> Dict[str, Callable]:
    """Return the feature extractors used to train the 2018 model."""
    return {
        'hoc': partial(extract_hoc_features, normalize=True, include_ratios=True),
        'constellation': extract_constellation_features,
        'spectral': partial(extract_spectral_features, n_fft=256),
        'instantaneous': extract_instantaneous_features,
        'envelope': extract_envelope_features,
        'cyclo': extract_cyclostationary_features,
        'trajectory': extract_trajectory_features,
        'amplitude_domain': extract_amplitude_domain_features,
        'phase_domain': extract_phase_domain_features,
        'cross_domain': extract_cross_domain_features,
        'psk_trimmed_features': extract_psk_trimmed_features,
    }


def create_radioml2018_hybrid_modules() -> Dict[str, Callable]:
    """Return lazy factories for hybrid tree nodes.

    The factory only imports torch-backed QAM code when a frame actually
    routes into the hybrid node, so old SVM-only models keep loading
    without torch/GPU objects.
    """
    def _qam_iq_hybrid(config, model_dir):
        from src.classification.qam_hybrid_node import QAMHybridNodeRuntime
        return QAMHybridNodeRuntime(config, model_dir)

    return {'qam_iq_hybrid': _qam_iq_hybrid}


def load_radioml2018_classifier(filepath: str):
    """Load a RadioML 2018 model with its matching feature extractors."""
    from src.classification.hierarchical import HierarchicalClassifier

    return HierarchicalClassifier.load(
        filepath,
        feature_modules=create_radioml2018_feature_modules(),
        hybrid_modules=create_radioml2018_hybrid_modules(),
    )
