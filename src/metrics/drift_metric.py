"""
Data Drift Detection Metric Implementation for AI Security Evaluation Framework

This module implements comprehensive data drift detection using statistical methods:
- Kolmogorov-Smirnov (K-S) test for numerical features
- Jensen-Shannon distance for categorical features

It integrates with the a4s-eval framework using the @data_metric decorator.

Author: Farhad Anwari
Course: AI and Cybersecurity, University of Luxembourg
Milestone: 2
"""

import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp

from a4s_eval.data_model.evaluation import Dataset, DataShape, FeatureType
from a4s_eval.data_model.measure import Measure
from a4s_eval.metric_registries.data_metric_registry import data_metric
from a4s_eval.utils.logging import get_logger

logger = get_logger()


def numerical_drift_test(x_ref: "pd.Series[float]", x_new: "pd.Series[float]") -> float:
    """
    Calculate drift between two numerical distributions using Kolmogorov-Smirnov test.
    
    The K-S test measures the maximum distance between the empirical cumulative
    distribution functions (ECDFs) of two distributions:
    
        D = max|F_ref(x) - F_new(x)|
    
    This is a non-parametric test that makes no assumptions about the underlying
    distribution shape, making it suitable for detecting both location and scale shifts.
    
    Args:
        x_ref: Reference distribution as pandas Series (e.g., training data)
        x_new: New distribution to compare against reference (e.g., current data)

    Returns:
        float: K-S statistic (D) in range [0, 1]
               - 0 = identical distributions
               - 1 = completely different distributions
               
    Notes:
        - Automatically drops NaN values from both series
        - Returns 0.0 if either series is empty after NaN removal
        - Suitable for detecting distribution shifts in continuous features
    """
    x_ref = x_ref.dropna()
    x_new = x_new.dropna()

    # Check if data is empty after dropping NaNs to avoid crash
    if x_ref.empty or x_new.empty:
        logger.warning("One of the series is empty after dropping NaNs. Returning 0.0")
        return 0.0

    result = ks_2samp(x_ref, x_new)
    distance = result.statistic
    logger.debug(f"K-S statistic computed: {distance}")
    return distance


def categorical_drift_test(x_ref: "pd.Series[int]", x_new: "pd.Series[int]") -> float:
    """
    Calculate drift between two categorical distributions using Jensen-Shannon distance.
    
    Jensen-Shannon distance is the square root of Jensen-Shannon divergence, which is
    a symmetric KL divergence metric:
    
        JS(P, Q) = sqrt(0.5 * KL(P||M) + 0.5 * KL(Q||M))
        where M = 0.5 * (P + Q)
    
    This metric is symmetric (treats both distributions equally), bounded [0, 1],
    and is a true metric (satisfies triangle inequality).

    Args:
        x_ref: Reference distribution as pandas Series (e.g., training data)
        x_new: New distribution to compare against reference (e.g., current data)

    Returns:
        float: Jensen-Shannon distance in range [0, 1]
               - 0 = identical distributions
               - 1 = completely different distributions
               
    Notes:
        - Automatically handles categories present in only one distribution
        - Fills missing categories with probability 0
        - Suitable for detecting distribution shifts in categorical features
    """
    logger.debug(
        f"Computing categorical drift test - Reference shape: {x_ref.shape}, New shape: {x_new.shape}"
    )

    # Get all unique values from both series
    all_categories = pd.Index(x_ref.unique()).union(pd.Index(x_new.unique()))
    logger.debug(f"Total unique categories: {len(all_categories)}")

    # Compute normalized value counts for both distributions
    ref_counts = x_ref.value_counts(normalize=True)
    new_counts = x_new.value_counts(normalize=True)

    # Reindex to ensure both have the same categories (fill missing with 0)
    ref_dist = ref_counts.reindex(all_categories, fill_value=0.0)
    new_dist = new_counts.reindex(all_categories, fill_value=0.0)

    distance = jensenshannon(ref_dist.to_numpy(), new_dist.to_numpy())
    logger.debug(f"Jensen-Shannon distance computed: {distance}")
    return distance


def feature_drift_test(
    x_ref: "pd.Series[float]",
    x_new: "pd.Series[float]",
    feature_type: FeatureType,
    date: pd.Timestamp,
) -> Measure:
    """
    Calculate drift for a specific feature based on its type.
    
    Automatically selects the appropriate drift test:
    - Numerical features (INTEGER, FLOAT): Kolmogorov-Smirnov test
    - Categorical features: Jensen-Shannon distance

    Args:
        x_ref: Reference distribution for the feature
        x_new: New distribution to compare
        feature_type: Type of the feature from FeatureType enum
        date: Timestamp for the metric record

    Returns:
        Measure: Drift metric object with:
                 - name: "ks_statistic" (numerical) or "jensenshannon" (categorical)
                 - score: Computed drift value [0, 1]
                 - time: Timestamp of evaluation

    Raises:
        ValueError: If feature type is not supported (not FLOAT, INTEGER, or CATEGORICAL)
        
    Notes:
        - Ensures metric name matches the statistical test used
        - Converts timestamps to Python datetime for framework compatibility
    """
    logger.debug(f"Computing feature drift test for feature type: {feature_type}")

    if feature_type == FeatureType.INTEGER or feature_type == FeatureType.FLOAT:
        score = numerical_drift_test(x_ref, x_new)
        metric = Measure(
            name="ks_statistic",
            score=score,
            time=date.to_pydatetime(),
        )
        logger.debug(f"Created numerical drift metric: {metric.name} = {metric.score}")
        return metric

    elif feature_type == FeatureType.CATEGORICAL:
        score = categorical_drift_test(x_ref, x_new)
        metric = Measure(
            name="jensenshannon",
            score=score,
            time=date.to_pydatetime(),
        )
        logger.debug(
            f"Created categorical drift metric: {metric.name} = {metric.score}"
        )
        return metric
    else:
        logger.error(f"Unsupported feature type: {feature_type}")
        raise ValueError(f"Feature type {feature_type} not supported")


@data_metric(name="Data drift")
def data_drift_metric(
    datashape: DataShape, reference: Dataset, evaluated: Dataset
) -> list[Measure]:
    """
    Calculate drift for all features between reference and evaluated datasets.
    
    This is the main entry point metric that evaluates data drift across all
    features in a dataset. It applies appropriate statistical tests based on
    feature types and returns a comprehensive drift assessment.
    
    The metric compares the reference dataset (typically training data) against
    the evaluated dataset (typically current/test data) for each time window.
    Time windowing is handled at a higher level by the evaluation framework.

    Args:
        datashape: DataShape object with feature definitions and types
        reference: The reference dataset (e.g., model training dataset)
        evaluated: The evaluated dataset (e.g., current time window)

    Returns:
        list[Measure]: List of drift metrics, one per feature
                       Each measure contains:
                       - name: "ks_statistic" or "jensenshannon"
                       - score: Drift value [0, 1]
                       - feature_pid: Feature identifier
                       - time: Evaluation timestamp
                       
    Notes:
        - Evaluates all features defined in datashape
        - Automatic feature type detection (numerical vs categorical)
        - Preserves feature PIDs from evaluated dataset
        - Timestamp extracted from maximum date in evaluated dataset
        - Robust handling of NaN values and edge cases
    """
    logger.debug(
        f"Starting data drift evaluation - Reference shape: {reference.data.shape}, Evaluated shape: {evaluated.data.shape}"
    )

    # Get the current date from the evaluated dataset
    date_feature = datashape.date.name
    date = pd.to_datetime(evaluated.data[date_feature]).max()
    logger.debug(f"Evaluation date: {date}")

    metrics = []
    logger.debug(f"Processing {len(reference.shape.features)} features")

    # Get feature name / feature pid mapping from evaluated dataset
    test_feature_name_pid_mapping = {
        _feature.name: _feature.pid for _feature in evaluated.shape.features
    }

    # Loop through all features in the project expected datashape
    for feature in datashape.features:
        logger.debug(
            f"Processing feature: {feature.name} (type: {feature.feature_type})"
        )
        feature_type = feature.feature_type
        x_ref_feature = reference.data[feature.name]
        x_new_feature = evaluated.data[feature.name]

        metric = feature_drift_test(x_ref_feature, x_new_feature, feature_type, date)

        # Set correct feature pid (from evaluated dataset)
        metric.feature_pid = test_feature_name_pid_mapping.get(feature.name, None)
        metrics.append(metric)
        logger.debug(
            f"Added metric for feature {feature.name}: {metric.name} = {metric.score}"
        )

    logger.debug(f"Data drift evaluation completed - Generated {len(metrics)} metrics")
    return metrics
