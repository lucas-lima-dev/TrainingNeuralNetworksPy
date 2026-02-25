"""
Dataset construction for training and inference.
"""

import tensorflow as tf
from typing import List, Tuple

from data.normalization import normalize_age


def create_training_tensors() -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Creates the same toy dataset used in the JS example.
    """

    # Input vectors already:
    # - normalized
    # - one-hot encoded
    #
    # Order:
    # [age, blue, red, green, SP, RJ, Curitiba]
    people = [
        [0.33, 1, 0, 0, 1, 0, 0],  # Erick
        [0.0, 0, 1, 0, 0, 1, 0],   # Ana
        [1.0, 0, 0, 1, 0, 0, 1],   # Carlos
    ]

    # Labels in one-hot encoding
    # [premium, medium, basic]
    labels = [
        [1, 0, 0],  # premium
        [0, 1, 0],  # medium
        [0, 0, 1],  # basic
    ]

    # Convert to tensors (neural networks only understand numbers)
    xs = tf.constant(people, dtype=tf.float32)
    ys = tf.constant(labels, dtype=tf.float32)
    return xs, ys


def create_sample_input() -> List[List[float]]:
    """
    Creates the same inference example as the JS version.
    """

    normalized_age = normalize_age(28, 25, 40)

    # Same feature order as training!
    return [
        [
            normalized_age,
            1,  # blue
            0,  # red
            0,  # green
            0,  # São Paulo
            1,  # Rio
            0,  # Curitiba
        ]
    ]
