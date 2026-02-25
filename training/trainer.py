"""
Model training logic.
"""

import keras
import tensorflow as tf


def train_model(
    model: keras.Model,
    xs: tf.Tensor,
    ys: tf.Tensor,
    epochs: int = 100,
) -> keras.Model:
    """
    Trains the model and returns it (useful for chaining and testing).
    """

    # Training loop
    # epochs = how many times the model sees the dataset
    # shuffle = randomizes order to avoid bias
    # verbose=0 = silent training (clean output)
    model.fit(
        xs,
        ys,
        epochs=epochs,
        shuffle=True,
        verbose=0,
    )
    return model
