import os

from fora import registry

# Tests never touch a shared registry. The production default ("../registry", the folder beside the worktree) would
# put every temporary root's registry in the system temp folder and a test run from the worktree root into the real
# shared registry: tests resolve state/registry under their own temporary root instead (FORA_REGISTRY is unset).
os.environ.pop("FORA_REGISTRY", None)
registry.DEFAULT_PATH = "state/registry"
