import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np

script_dir = Path(__file__).resolve().parent
default_input = script_dir / "Metro_Interstate_Traffic_Volume.csv"

# --------------------------------------------------------------------------- #
# Configure Logger
# --------------------------------------------------------------------------- #

log_file = script_dir / "pipeline.log"
log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

def setup_logging(log_file = log_file, console_level=logging.DEBUG, file_mode="w"):
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(log_format)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode=file_mode)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

logger = logging.getLogger(__name__)

class PipelineError(Exception):
    """raised when the pipeline cannot complete"""