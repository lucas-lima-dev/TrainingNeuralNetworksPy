"""
Application orchestration layer.
Coordinates the full ML pipeline.
"""

from core.config import UNITS, EPOCHS, RANDOM_SEED
from core.constants import INPUT_SHAPE
from data.dataset import create_training_tensors, create_sample_input
from model.network import build_model
from training.trainer import train_model
from inference.predictor import predict_probabilities
from utils.seed import set_seed


def run_demo() -> None:
    """
    Full pipeline:
    - Build model
    - Train model
    - Run inference
    """

    set_seed(RANDOM_SEED)

    # Create dataset
    xs, ys = create_training_tensors()

    # Build + train
    model = build_model(units=UNITS, input_shape=INPUT_SHAPE)
    train_model(model, xs, ys, epochs=EPOCHS)

    # Run prediction
    sample = create_sample_input()
    predictions = predict_probabilities(model, sample)

    # Pretty print results
    for label, prob in predictions:
        print(f"{label} ({prob * 100:.2f}%)")
