"""Compatibility alias; implementation lives in evaluation.regression."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("evaluation.regression")
