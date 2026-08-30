"""LitServe entrypoint for the ProteinMPNN worker (protwork.serve)."""

from protwork import OffloadConfig, serve
from protwork.utils.logging import configure_logging

from proteinmpnn_worker import config
from proteinmpnn_worker.model import ProteinMPNNRouter

configure_logging(config.LOG_LEVEL, "proteinmpnn_worker", "protwork")

if __name__ == "__main__":
    offload_config = OffloadConfig.from_env()
    offload_config.output_dir = config.OUTPUT_DIR
    offload_config.k_sink = config.K_SINK
    offload_config.ce_type_prefix = config.CE_TYPE_PREFIX
    offload_config.ce_source = config.CE_SOURCE
    serve(
        model_id=config.MODEL_ID,
        model_class=ProteinMPNNRouter,
        offload_config=offload_config,
        port=config.PORT,
        device=config.DEVICE,
    )
