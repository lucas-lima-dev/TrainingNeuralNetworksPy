"""
Configuration settings for model training.
"""

# Model architecture configuration
# I used 80 neurons because there's little training data.
UNITS: int = 80

# Training configuration
EPOCHS: int = 100

# Reproducibility configuration
RANDOM_SEED: int = 42
