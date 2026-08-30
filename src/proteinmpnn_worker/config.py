"""Worker configuration (env vars + defaults). Read at ``setup``/serve time."""

import os

LOG_LEVEL = os.getenv("LOG_LEVEL", os.getenv("LOGLEVEL", "INFO"))
LOGLEVEL = LOG_LEVEL  # back-compat alias

# Worker identity. The router serves ALL variants; the per-request ``model_id``
# selects the variant, so this is just the worker's name (storage keys use the
# request's model_id, not this).
MODEL_ID = os.getenv("MODEL_ID", "proteinmpnn")

# Weights mirror root containing the upstream family folders
# (vanilla_/soluble_/ca_model_weights). Local dir in dev (the ProteinMPNN clone),
# s3:// in prod (openprotein-pretrained-models-us-east-1); see weights.WeightStore.
MODELS_DIR = os.getenv("MODELS_DIR", "ProteinMPNN")
MODELS_CACHE_DIR = os.getenv("MODELS_CACHE_DIR")  # local cache for remote (s3) weights

# Structure artifact store used to resolve a request's ``query_path``.
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", ".")

# Offload output store + CloudEvents (consumed by protwork.serve/OffloadConfig).
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/tmp/store")
K_SINK = os.getenv("K_SINK")
CE_TYPE_PREFIX = os.getenv("RESULT_PROCESSOR_CE_TYPE", "ai.openprotein.fold")
CE_SOURCE = os.getenv("RESULT_PROCESSOR_CE_SOURCE", "openprotein.ai/proteinmpnn-worker")

PORT = int(os.getenv("PORT", "8080"))

# Serving device. "auto" picks cuda/mps/cpu; set "cpu" for CPU-only hosts (LitServe's
# accelerator auto-detection can disagree with torch.cuda.is_available()).
DEVICE = os.getenv("DEVICE", "auto")
