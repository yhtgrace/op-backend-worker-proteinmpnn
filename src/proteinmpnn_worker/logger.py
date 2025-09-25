"""Logging setup."""

import logging
import uuid


def init_logging(level: str) -> logging.Logger:
    logger = logging.getLogger(__name__)
    logger.setLevel(level=level)
    # # create console handler and set level to debug
    # ch = logging.StreamHandler()
    # ch.setLevel(logging.DEBUG)

    # # create formatter
    # formatter = logging.Formatter(logging.BASIC_FORMAT)

    # # add formatter to ch
    # ch.setFormatter(formatter)

    # # add ch to logger
    # logger.addHandler(ch)
    # # TODO - set up different log handlers
    return logger


class IDFilter(logging.Filter):
    def __init__(self, id: uuid.UUID):
        super().__init__()
        self.id = id

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = f"[{self.id}] {record.msg}"
        return True


def init_app_logger(id: uuid.UUID, logger: logging.Logger) -> logging.Logger:
    """Initializes a logger with an ID prefix."""
    logger.addFilter(IDFilter(id))
    return logger
