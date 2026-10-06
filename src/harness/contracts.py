"""Compatibility alias; implementation lives in contracts.episode."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("contracts.episode")
