"""
Core constants for the ML user classifier.
"""

from typing import Tuple

# Input vector size:
# 1 normalized age + 3 colors + 3 locations = 7 features
INPUT_SHAPE: Tuple[int] = (7,)

# Number of output classes
# [premium, medium, basic]
NUM_CLASSES: int = 3
