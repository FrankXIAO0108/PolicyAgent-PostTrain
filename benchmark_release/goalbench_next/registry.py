"""Explicit trusted registration; task contents cannot import executable plugins."""
import inspect
from pathlib import Path

from goalbench.io import file_sha, sha


class Registry:
    def __init__(self):
        self.domains, self.adapters = {}, {}
        self.registration_sha256 = None

    def add_domain(self, plugin):
        if plugin.name in self.domains:
            raise ValueError("Duplicate domain registration")
        self.domains[plugin.name] = plugin

    def add_adapter(self, name, factory, version, config=None, supports=None, mode="EXTERNAL_AGENT"):
        if name in self.adapters or not callable(factory):
            raise ValueError("Duplicate/invalid adapter registration")
        from goalbench._vendor.contracts.request_ledger import _safe
        from goalbench.io import canonical
        _safe(config or {})
        canonical(config or {})
        if mode not in {"EXTERNAL_AGENT", "SCRIPTED_ENGINEERING", "REAL_MODEL"}:
            raise ValueError("Invalid inference mode")
        self.adapters[name] = {"factory": factory, "version": version, "config": config or {}, "supports": set(supports or []), "mode": mode}

    def domain(self, name):
        if name not in self.domains:
            raise ValueError("Domain is not explicitly registered: " + str(name))
        return self.domains[name]

    def agent(self, name, domain):
        record = self.adapters.get(name)
        if not record or (record["supports"] and domain not in record["supports"]):
            raise ValueError("Adapter does not support domain")
        return record["factory"](**record["config"])

    def binding(self, domains, agents):
        def source(value):
            path = inspect.getsourcefile(value if inspect.isclass(value) or inspect.isfunction(value) else type(value))
            if not path:
                raise ValueError("Plugin/adapter needs inspectable source for frozen runs")
            return file_sha(Path(path))
        return {"registration_sha256": self.registration_sha256,
                "domains": {d: {"version": self.domain(d).version, "source_sha256": source(self.domain(d)), "environment": self.domain(d).binding()} for d in sorted(domains)},
                "adapters": {a: {"version": self.adapters[a]["version"], "source_sha256": source(self.adapters[a]["factory"]),
                                  "config": self.adapters[a]["config"], "config_sha256": sha(self.adapters[a]["config"]),
                                  "supports": sorted(self.adapters[a]["supports"]), "mode": self.adapters[a]["mode"]} for a in sorted(agents)}}


def defaults():
    from goalbench_next.domains.retail import RetailDomain
    from goalbench_next.domains.workspace import WorkspaceDomain
    from goalbench_next.adapters.retail import RetailRuleAdapter, RetailControllerAdapter
    from goalbench_next.adapters.workspace import WorkspaceRuleAdapter
    registry = Registry()
    registry.add_domain(RetailDomain())
    registry.add_domain(WorkspaceDomain())
    registry.add_adapter("retail-rule", RetailRuleAdapter, "1", supports=["retail"], mode="SCRIPTED_ENGINEERING")
    registry.add_adapter("retail-controller", RetailControllerAdapter, "1", supports=["retail"], mode="SCRIPTED_ENGINEERING")
    registry.add_adapter("workspace-rule", WorkspaceRuleAdapter, "1", supports=["workspace"], mode="SCRIPTED_ENGINEERING")
    return registry


def load(specification=None):
    """Executable registry only from an explicit caller flag, never from tasks."""
    if specification is None:
        return defaults()
    import importlib
    import re
    if not isinstance(specification, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*:[a-zA-Z_][a-zA-Z0-9_]*", specification):
        raise ValueError("Use trusted module:registry_factory")
    module, name = specification.split(":", 1)
    factory = getattr(importlib.import_module(module), name)
    registry = factory()
    if not isinstance(registry, Registry):
        raise ValueError("Factory must return a Registry")
    path = inspect.getsourcefile(factory)
    if not path:
        raise ValueError("Registry source required")
    registry.registration_sha256 = file_sha(path)
    return registry
