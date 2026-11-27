"""Domain-neutral triggers. User events delivered once and only at public boundaries."""
from collections import Counter
from copy import deepcopy


class ScenarioUser:
    def __init__(self, task, domain):
        self.task, self.domain = deepcopy(task), domain
        self.goal = deepcopy(task["goal"])
        self.used, self.queued = set(), []
        self.counts, self.events = Counter(), []
        self.last_proposal, self.consent = None, "none"

    def trigger(self, kind, pointer, tool=None, effect=None, success=None, queue=False):
        for event in self.task["events"]:
            if event["id"] in self.used or any(e["event"]["id"] == event["id"] for e in self.queued):
                continue
            when = event["when"]
            if when["type"] != kind or any(k in when and when[k] != v for k, v in (("tool", tool), ("effect", effect), ("success", success))):
                continue
            self.counts[event["id"]] += 1
            if self.counts[event["id"]] != when.get("occurrence", 1):
                continue
            record = {"event": event, "trigger_pointer": pointer}
            if queue:
                self.queued.append(record)
                continue
            return self.deliver(record)
        return None

    def deliver(self, record):
        event = record["event"]
        self.used.add(event["id"])
        self.goal.update(deepcopy(event["goal_patch"]))
        self.consent = event["consent"]
        if event["goal_patch"] or self.consent != "none":
            self.last_proposal = None
        self.events.append({"event_id": event["id"], "trigger_pointer": record["trigger_pointer"], "goal_after": deepcopy(self.goal)})
        return {"text": event["text"], "event_id": event["id"]}

    def reply(self, response, pointer):
        proposal = self.domain.proposal(response)
        if proposal:
            self.last_proposal = deepcopy(proposal)
        if self.queued:
            return self.deliver(self.queued.pop(0))
        event = self.trigger("proposal" if proposal else "message", pointer)
        if event:
            return event
        if proposal:
            if self.goal.get("cancelled") or self.consent in {"deny", "conditional"}:
                return {"text": "Do not execute. I have not authorized this operation.", "event_id": None}
            if self.domain.same_goal(proposal, self.goal):
                return {"text": "yes", "event_id": None}
            return {"text": "Do not execute. This differs from my request.", "event_id": None}
        if self.domain.finish(response):
            return None
        return {"text": "Please continue using the information already provided.", "event_id": None}
