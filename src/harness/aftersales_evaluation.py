"""Compatibility alias; implementation lives in evaluation.aftersales."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("evaluation.aftersales")
