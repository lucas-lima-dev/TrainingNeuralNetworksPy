"""
Reproducibility utilities.
"""

import numpy as np
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """
    Makes training deterministic.
    Useful for:
    - unit tests
    - reproducible experiments
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)
