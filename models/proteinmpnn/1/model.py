from modelcore.events import CloudeventsOutputHandler, NullEventHandler
from modelcore.vector_store import FSSpecVectorStore
from modeltriton.model import TritonPythonModel as Base
from proteinmpnn_worker import config
from proteinmpnn_worker.handler import ProteinMPNNHandler


class TritonPythonModel(Base):

    def __init__(self):
        output_store = FSSpecVectorStore(root_path=config.OUTPUT_DIR)
        if config.K_SINK is not None:
            event_handler = CloudeventsOutputHandler(
                type_prefix=config.CE_TYPE_PREFIX,
                source=config.CE_SOURCE,
                sink=config.K_SINK,
            )
        else:
            event_handler = NullEventHandler()
        super().__init__(output_store, event_handler)

    def init_model(self, model_id: str):
        return ProteinMPNNHandler(model_id)
