"""
Accuracy Metric Implementation for AI Security Evaluation Framework

This module implements the accuracy metric for model performance monitoring.
It integrates with the a4s-eval framework using the @model_metric decorator.

Author: Farhad Anwari
Course: AI and Cybersecurity, University of Luxembourg
Milestone: 1
"""

import pandas as pd
from typing import List
import torch
import datetime

from a4s_eval.data_model.evaluation import DataShape, Dataset, Model, FeatureType
from a4s_eval.data_model.measure import Measure
from a4s_eval.metric_registries.model_metric_registry import model_metric
from a4s_eval.service.model_functional import FunctionalModel


@model_metric(name="accuracy")
def accuracy(
    datashape: DataShape,
    model: Model,
    dataset: Dataset,
    functional_model: FunctionalModel,
) -> List[Measure]:
    """
    Calculates the accuracy of the model's predictions against the true labels.
    
    This metric computes the fraction of correct predictions made by the model
    on the provided dataset. Accuracy is calculated as:
    
        accuracy = (number of correct predictions) / (total predictions)
    
    Args:
        datashape: DataShape object containing feature and target metadata
        model: Model object (included for framework interface compliance)
        dataset: Dataset object with features and target values
        functional_model: Callable model with predict() method
        
    Returns:
        List[Measure]: Single measure containing the accuracy score [0, 1]
        
    Notes:
        - Score range: [0.0, 1.0] where 1.0 = perfect predictions
        - Timestamp extracted from the maximum date in the dataset
        - Supports batch processing through PyTorch tensor conversion
    """
    target_name = datashape.target.name
    date_name = datashape.date.name

    y_true = dataset.data[target_name]

    # Get the names of only the feature columns
    feature_names = [f.name for f in datashape.features]
    features_df = dataset.data[feature_names]

    # Convert to tensor and predict
    features_tensor = torch.tensor(features_df.values, dtype=torch.float32)
    y_pred = functional_model.predict(features_tensor)

    # Calculate score
    correct_predictions = sum(1 for true, pred in zip(y_true.values, y_pred) if true == pred)
    total_predictions = len(y_true)
    score = correct_predictions / total_predictions if total_predictions > 0 else 0.0

    # Get the timestamp from the data
    max_date = pd.to_datetime(dataset.data[date_name]).max()
    timestamp = max_date.to_pydatetime()

    # Create the Measure object with the correct argument names
    return [Measure(name="accuracy", score=score, time=timestamp)]
