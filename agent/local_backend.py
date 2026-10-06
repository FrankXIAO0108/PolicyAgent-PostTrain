"""Bounded offline CPU inference adapter for the existing Agent proposal interface."""
from __future__ import annotations
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
from uuid import uuid4

from tau2.data_model.message import AssistantMessage, ToolCall


class ModelProtocolError(ValueError):
    pass


class EmptyModelResponse(ModelProtocolError):
    """A completed generation contains no public action; transport is not retried."""


def parse_completion(response):
    if response.get("error_type"):
        raise ModelProtocolError("Worker error: " + response["error_type"])
    if response.get("finish_reason") != "stop":
        raise ModelProtocolError("Incomplete model output; no tool execution allowed")
    text = response["text"]
    if not isinstance(text, str) or not text.strip():
        raise EmptyModelResponse("Empty model response")
    # Keep hidden model reasoning out of the public response; raw generation remains in the receipt.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise EmptyModelResponse("Empty public model response")
    if "<think>" in text or "</think>" in text:
        raise ModelProtocolError("Unclosed reasoning block")
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S)
    residue = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    if not blocks:
        if "<tool_call" in text or "</tool_call>" in text:
            raise ModelProtocolError("Incomplete tool markup")
        return AssistantMessage.text(text, usage=response.get("usage"),
                                     generation_time_seconds=response.get("elapsed_seconds"))
    if residue or len(blocks) != 1:
        raise ModelProtocolError("Mixed text/tools or multiple tools")
    try:
        value = json.loads(blocks[0])
        if set(value) != {"name", "arguments"} or not isinstance(value["name"], str) or not isinstance(value["arguments"], dict):
            raise ValueError("Wrong tool schema")
    except (ValueError, TypeError) as exc:
        raise ModelProtocolError("Malformed tool JSON") from exc
    return AssistantMessage(role="assistant", tool_calls=[ToolCall(id="local-" + uuid4().hex,
                            name=value["name"], arguments=value["arguments"])], usage=response.get("usage"),
                            generation_time_seconds=response.get("elapsed_seconds"))


def chat_messages(messages):
    result = []
    calls = {}
    for m in messages:
        row = {"role": m.role, "content": m.content or ""}
        if m.role == "assistant" and m.tool_calls:
            calls.update({c.id: c.name for c in m.tool_calls})
            row["tool_calls"] = [{"type": "function", "id": c.id,
                                  "function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls]
        if m.role == "tool":
            row["tool_call_id"] = m.id
            if m.id not in calls:
                raise ModelProtocolError("Unbound tool result")
            row["name"] = calls[m.id]
        result.append(row)
    return result


class LocalCheckpointProposer:
    def __init__(self, *, python, checkpoint, output_dir, timeout=180, load_timeout=180,
                 max_tokens=256, context_limit=8192, threads=4, device="cpu"):
        if device not in {"cpu", "cuda"}:
            raise ValueError("Explicit cpu or cuda device required")
        self.device = device
        if not 1 <= max_tokens <= 1024 or not 1 <= timeout <= 300 or not 1 <= threads <= 8:
            raise ValueError("Local inference budget out of bounds")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        self.timeout, self.max_tokens, self.context_limit = timeout, max_tokens, context_limit
        self.last_receipt = None
        self.responses = queue.Queue()
        self.stderr = (output_dir / "worker.stderr.log").open("x", encoding="utf-8")
        self.receipts = (output_dir / "inference.jsonl").open("x", encoding="utf-8")
        env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}
        command = [str(python), "-u", "-m", "agent.local_model_worker",
                   "--checkpoint", str(checkpoint), "--threads", str(threads), "--device", device]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.stderr, text=True, encoding="utf-8", env=env,
                                            cwd=Path(__file__).resolve().parents[1],
                                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        except BaseException:
            self.stderr.close()
            self.receipts.close()
            raise
        def read():
            for line in self.process.stdout:
                self.responses.put(line)
            self.responses.put(None)
        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        try:
            self.metadata = self._read(load_timeout)
            if not self.metadata.get("ready"):
                raise RuntimeError("Local model did not become ready")
        except BaseException:
            self.close()
            raise

    def _read(self, timeout):
        try:
            line = self.responses.get(timeout=timeout)
        except queue.Empty as exc:
            self.process.kill()
            self.process.wait()
            raise TimeoutError("Local inference time budget exceeded") from exc
        if line is None:
            raise RuntimeError("Local model worker exited")
        return json.loads(line)

    def __call__(self, **kwargs):
        self.last_receipt = None
        if kwargs.get("temperature", 0.0) != 0.0:
            raise ValueError("Local smoke uses greedy temperature=0 only")
        request = {"messages": chat_messages(kwargs["messages"]),
                   "tools": [t.openai_schema for t in kwargs["tools"]],
                   "max_tokens": self.max_tokens, "context_limit": self.context_limit,
                   "seed": kwargs.get("seed", 300)}
        self.last_receipt = {"backend": "offline_transformers_" + self.device, "model_input": request}
        try:
            self.process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            response = self._read(self.timeout)
            self.last_receipt["response"] = response
            return parse_completion(response)
        except Exception as exc:
            self.last_receipt["error_type"] = type(exc).__name__
            raise
        finally:
            self.receipts.write(json.dumps(self.last_receipt, ensure_ascii=False) + "\n")
            self.receipts.flush()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.stderr, self.receipts):
            stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
