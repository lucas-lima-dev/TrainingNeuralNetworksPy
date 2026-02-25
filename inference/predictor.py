"""
Model inference logic.
"""

import keras
import tensorflow as tf
from typing import List, Tuple

from core.labels import LABEL_NAMES


def predict_probabilities(
    model: keras.Model,
    input_vector: List[List[float]],
) -> List[Tuple[str, float]]:
    """
    Runs inference and returns sorted probabilities.

    Equivalent to the tfjs predict() function.
    """

    # Convert Python list → TensorFlow tensor
    tensor_input = tf.constant(input_vector, dtype=tf.float32)

    # Model prediction
    # Output shape: [batch_size, 3]
    # Each value = probability of a class
    predictions = model.predict(tensor_input, verbose=0)[0]

    # Zip labels with probabilities
    results = list(zip(LABEL_NAMES, predictions))

    # Sort by highest probability first
    results.sort(key=lambda x: x[1], reverse=True)
    return results
