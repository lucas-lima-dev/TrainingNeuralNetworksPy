"""
Data normalization utilities.
"""


def normalize_age(age: int, min_age: int, max_age: int) -> float:
    """
    Min-max normalization.

    Example:
    (28 - 25) / (40 - 25) = 0.2
    """
    return (age - min_age) / (max_age - min_age)
