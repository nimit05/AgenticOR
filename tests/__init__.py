import os

# Tests never touch a shared registry: each one resolves state/registry under its own temporary root.
os.environ.pop("FORA_REGISTRY", None)
