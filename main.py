"""
ML User Classifier - Entry Point

Simplified entry point that delegates to the application pipeline.
All business logic has been moved to dedicated modules.
"""

from app.pipeline import run_demo


if __name__ == "__main__":
    run_demo()
