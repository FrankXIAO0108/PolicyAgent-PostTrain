"""Compatibility alias; implementation lives in agent.aftersales."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("agent.aftersales")
