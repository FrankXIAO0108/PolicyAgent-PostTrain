"""Compatibility facade for separated model and post-training interfaces."""
from contracts.model import checkpoint_config as checkpoint_config, inspect_checkpoint as inspect_checkpoint

def export_candidate(*args, **kwargs):
    from posttrain.data import export_candidate as implementation
    return implementation(*args, **kwargs)

def training_preflight(*args, **kwargs):
    from posttrain.data import training_preflight as implementation
    return implementation(*args, **kwargs)
