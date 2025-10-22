import os

LOGLEVEL = os.getenv("LOGLEVEL", default="INFO")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/tmp/store")

K_SINK = os.getenv("K_SINK")
CE_TYPE_PREFIX = os.getenv("RESULT_PROCESSOR_CE_TYPE", default="ai.openprotein.fold")
CE_SOURCE = os.getenv(
    "RESULT_PROCESSOR_CE_SOURCE", default="openprotein.ai/proteinmpnn-worker"
)
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", default=".")
