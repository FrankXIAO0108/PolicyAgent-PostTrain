"""Logical weight publication. No RPC, GPU transfer or KV cache exists in this demo."""
from .contracts import PolicySnapshot


class WeightPublisher:
    def __init__(self, initial: PolicySnapshot):
        self.current = initial

    def publish(self, snapshot: PolicySnapshot) -> None:
        if snapshot.backend != self.current.backend or snapshot.version != self.current.version + 1:
            raise ValueError("Weight publication must advance by exactly one version")
        self.current = snapshot

    def acquire(self) -> PolicySnapshot:
        return self.current

