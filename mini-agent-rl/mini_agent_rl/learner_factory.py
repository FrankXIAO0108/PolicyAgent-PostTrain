"""Optional learner selection; the default path never imports torch."""
from .contracts import PolicySnapshot
from .learner import ToyGRPOLearner


def build_learner(config, saved_state=None):
    implementation = config.get("learner", "analytic")
    if saved_state and saved_state["reference_logit"] != config["initial_logit"]:
        raise ValueError("Checkpoint changed the frozen reference policy")
    if implementation == "torch":
        try:
            from .torch_learner import TorchToyGRPOLearner
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise RuntimeError("Selected torch learner requires an existing PyTorch environment; no fallback/install") from exc
        cls = TorchToyGRPOLearner
    elif implementation == "analytic":
        cls = ToyGRPOLearner
    else:
        raise ValueError("Unknown learner implementation")
    learner = cls(config, PolicySnapshot(**saved_state["snapshot"]) if saved_state else None,
                  saved_state["reference_logit"] if saved_state else None)
    if saved_state:
        if implementation == "torch":
            learner.restore_optimizer(saved_state)
        elif saved_state["optimizer"] != learner.state_dict()["optimizer"]:
            raise ValueError("Checkpoint optimizer contract mismatch")
    metadata = {"implementation": implementation, "device": "cpu", "dtype": "float64"}
    if implementation == "torch":
        metadata["torch_version"] = learner.state_dict()["torch_version"]
    return learner, metadata

