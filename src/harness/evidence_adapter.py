"""Compatibility alias; implementation lives in evaluation.evidence_adapter."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("evaluation.evidence_adapter")
