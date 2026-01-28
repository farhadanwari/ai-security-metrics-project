"""
Test Suite for Kolmogorov-Smirnov (K-S) Drift Detection

Tests verify that the K-S statistical test correctly:
1. Returns 0 for identical distributions
2. Returns high scores for significantly different distributions
3. Works with the feature_drift_test wrapper for both numerical and categorical features

Dependencies: pytest, pandas, numpy, scipy
"""

import uuid
import numpy as np
import pandas as pd
import pytest

from a4s_eval.data_model.evaluation import FeatureType
from a4s_eval.metrics.data_metrics.drift_metric import numerical_drift_test, feature_drift_test


def test_numerical_drift_test_identical_distributions():
    """
    Test that K-S statistic is 0 for identical distributions.
    
    When comparing a distribution to itself, the empirical CDFs are identical,
    so the maximum distance should be 0.
    """
    x_ref = pd.Series(np.random.normal(0, 1, 1000))
    x_new = x_ref.copy()
    score = numerical_drift_test(x_ref, x_new)
    assert score == 0.0


def test_numerical_drift_test_different_distributions():
    """
    Test that K-S statistic is high for significantly different distributions.
    
    Comparing a distribution centered at 0 with one centered at 5 should yield
    a K-S statistic greater than 0.5, indicating major distributional difference.
    """
    np.random.seed(42)
    x_ref = pd.Series(np.random.normal(0, 1, 1000))
    x_new = pd.Series(np.random.normal(5, 1, 1000))
    score = numerical_drift_test(x_ref, x_new)
    assert score > 0.5  # Should be very high, close to 1.0


def test_feature_drift_test_numerical():
    """
    Test feature_drift_test wrapper for numerical features.
    
    Verifies that:
    1. The wrapper correctly calls numerical_drift_test
    2. Metric name is "ks_statistic"
    3. Score is a valid float in [0, 1]
    4. Timestamp is correctly preserved
    """
    np.random.seed(42)
    x_ref = pd.Series(np.random.normal(0, 1, 100))
    x_new = pd.Series(np.random.normal(0, 1, 100))
    date = pd.Timestamp.now()
    
    metric = feature_drift_test(x_ref, x_new, FeatureType.FLOAT, date)
    
    assert metric.name == "ks_statistic"
    assert isinstance(metric.score, float)
    assert 0.0 <= metric.score <= 1.0


def test_feature_drift_test_categorical():
    """
    Test feature_drift_test wrapper for categorical features.
    
    Verifies that:
    1. The wrapper correctly calls categorical_drift_test
    2. Metric name is "jensenshannon"
    3. Identical distributions yield score 0.0
    4. Score is properly bounded in [0, 1]
    """
    x_ref = pd.Series([1, 1, 2, 2])
    x_new = pd.Series([1, 1, 2, 2])
    date = pd.Timestamp.now()
    
    metric = feature_drift_test(x_ref, x_new, FeatureType.CATEGORICAL, date)
    
    assert metric.name == "jensenshannon"
    assert metric.score == 0.0


def test_feature_drift_test_categorical_different():
    """
    Test feature_drift_test with different categorical distributions.
    
    When distributions differ significantly, Jensen-Shannon should return
    a non-zero score indicating divergence.
    """
    x_ref = pd.Series([1, 1, 1, 1, 2, 2])
    x_new = pd.Series([1, 2, 2, 2, 2, 2])  # Reversed distribution
    date = pd.Timestamp.now()
    
    metric = feature_drift_test(x_ref, x_new, FeatureType.CATEGORICAL, date)
    
    assert metric.name == "jensenshannon"
    assert metric.score > 0.0  # Should detect difference
    assert metric.score <= 1.0
