"""Compatibility alias; implementation lives in agent.runtime."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("agent.runtime")
