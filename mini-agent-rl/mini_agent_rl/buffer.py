"""Bounded group queue. Partial groups/stale weights/duplicate consumption fail closed."""


class GroupBuffer:
    def __init__(self, capacity_groups=1, committed_groups=(), committed_samples=()):
        if capacity_groups < 1:
            raise ValueError("Buffer capacity must be positive")
        self.capacity = capacity_groups
        self.ready = {}
        self.leased = {}
        self.committed_groups = set(committed_groups)
        self.committed_samples = set(committed_samples)

    def put(self, group, *, group_size, snapshot):
        group.validate(group_size, snapshot)
        ids = {r.sample_id for r in group.trajectories}
        pending = {r.sample_id for g in (*self.ready.values(), *self.leased.values()) for r in g.trajectories}
        if group.group_id in self.committed_groups | self.ready.keys() | self.leased.keys():
            raise ValueError("Duplicate group")
        if ids & (pending | self.committed_samples):
            raise ValueError("Duplicate sample consumption")
        if len(self.ready) + len(self.leased) >= self.capacity:
            raise BufferError("Backpressure: group capacity reached")
        self.ready[group.group_id] = group

    def lease(self, group_id):
        group = self.ready.pop(group_id)
        self.leased[group_id] = group
        return group

    def ack(self, group_id):
        group = self.leased.pop(group_id)
        self.committed_groups.add(group_id)
        self.committed_samples.update(r.sample_id for r in group.trajectories)

    def state_dict(self):
        if self.ready or self.leased:
            raise RuntimeError("Checkpoint only at a drained update boundary")
        return {"committed_groups": sorted(self.committed_groups),
                "committed_samples": sorted(self.committed_samples)}

