"""
Neural network architecture definition.
"""

import keras
from typing import Tuple

from core.constants import NUM_CLASSES


def build_model(units: int, input_shape: Tuple[int]) -> keras.Model:
    """
    Builds a simple feed-forward neural network.

    Architecture:
    - Dense hidden layer with ReLU activation
    - Dense output layer with Softmax activation
    """

    # Sequential model = layers stacked in order (like tfjs sequential)
    model = keras.Sequential(
        [
            # First layer of the network
            # units = number of neurons (model capacity)
            # More neurons = more complexity the model can learn
            # but also more compute cost
            #
            # ReLU activation works like a filter:
            # If the signal is positive → let it pass
            # If zero or negative → discard it
            # Helps the network focus on useful patterns
            keras.Input(shape=input_shape),
            keras.layers.Dense(units=units, activation="relu"),
            # Output layer: 3 neurons
            # One neuron per category (premium, medium, basic)
            #
            # Softmax converts raw scores into probabilities
            # Output will always sum to 1.0
            keras.layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )

    # Compile = configure how the model learns
    model.compile(
        # Adam optimizer (Adaptive Moment Estimation)
        # A modern "personal trainer" for neural networks:
        # - Adapts learning rate automatically
        # - Uses historical gradients
        # - Fast and stable in most scenarios
        optimizer="adam",

        # Categorical crossentropy:
        # Measures the distance between:
        # - model prediction (probabilities)
        # - ground truth (one-hot vector)
        #
        # Example target:
        # premium = [1, 0, 0]
        #
        # The farther the prediction from the truth,
        # the higher the loss.
        loss="categorical_crossentropy",

        # Accuracy metric for monitoring training
        metrics=["accuracy"],
    )

    return model
