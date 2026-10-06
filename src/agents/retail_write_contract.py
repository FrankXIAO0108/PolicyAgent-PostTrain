"""Compatibility alias; implementation lives in agent.write_contract."""
import sys
from importlib import import_module
sys.modules[__name__] = import_module("agent.write_contract")
