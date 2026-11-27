"""Opt-in single-tool constrained decoding for an open TRL dialogue session.

No retries, JSON repairs, policy decisions or training-time logit changes.
"""
from copy import deepcopy
import hashlib
from importlib.metadata import version
import json

from contracts.tool_output import tool_payload


FORMAT = "single_tool_json_v1"


def check_output_format(value):
    if value not in {"unconstrained", FORMAT}:
        raise ValueError("Unsupported output format")
    return value


def tool_schema(tools):
    """Use public tool definitions only; never inject expected task arguments."""
    choices, names = [], set()
    for tool in tools:
        if tool.get("type") != "function":
            raise ValueError("Only function tools are supported")
        function = tool["function"]
        name, parameters = function["name"], deepcopy(function["parameters"])
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Invalid or duplicate tool name")
        if parameters.get("type") != "object":
            raise ValueError("Tool parameters must be an object schema")
        names.add(name)
        choices.append({"type": "object", "properties": {
            "name": {"type": "string", "enum": [name]}, "arguments": parameters,
        }, "required": ["name", "arguments"], "additionalProperties": False})
    # Requiring a tool is only appropriate where dialogue is itself a tool.
    if "respond_to_user" not in names:
        raise ValueError("Constrained mode requires the respond_to_user dialogue tool")
    return {"anyOf": choices}


def character_parser(schema):
    from lmformatenforcer import CharacterLevelParser, JsonSchemaParser

    class EnvelopeParser(CharacterLevelParser):
        # SequenceParser disables the JSON free-text shortcut while a closing
        # tag remains, traversing the entire Qwen vocabulary for every token.
        # Delegate only while JSON cannot end: a string cannot reach the tag.
        def __init__(self, body, phase="open", remaining="<tool_call>\n", config=None):
            super().__init__(config)
            self.body, self.phase, self.remaining = body, phase, remaining

        @property
        def config(self):
            return self._config

        @config.setter
        def config(self, value):
            self._config = value
            self.body.config = value

        def get_allowed_characters(self):
            if self.phase != "body":
                return self.remaining[:1]
            return self.body.get_allowed_characters() + ("<" if self.body.can_end() else "")

        def add_character(self, char):
            if char not in self.get_allowed_characters():
                raise ValueError("Character violates the tool envelope")
            if self.phase == "body":
                if char == "<" and self.body.can_end():
                    return EnvelopeParser(self.body, "close", "/tool_call>", self.config)
                return EnvelopeParser(self.body.add_character(char), "body", "", self.config)
            remaining = self.remaining[1:]
            phase = "body" if self.phase == "open" and not remaining else self.phase
            return EnvelopeParser(self.body, phase, remaining, self.config)

        def can_end(self):
            return self.phase == "close" and not self.remaining

        def shortcut_key(self):
            if self.phase == "body" and not self.body.can_end():
                return self.body.shortcut_key()
            return None

    return EnvelopeParser(JsonSchemaParser(schema))


def validate_completion(text, schema):
    from jsonschema import Draft202012Validator
    value = tool_payload(text)
    Draft202012Validator(schema).validate(value)
    return value


class ToolFormatConstraint:
    """Cache tokenizer vocabulary, but create a fresh parser on every turn."""
    def __init__(self, tokenizer):
        from lmformatenforcer import TokenEnforcerTokenizerData
        if version("lm-format-enforcer") != "0.11.3":
            raise ValueError("Use the validated lm-format-enforcer==0.11.3")
        # Use LMFE's public core API. Its bundled Transformers bridge imports
        # a module removed in Transformers 5; do not patch global HF modules.
        anchor = tokenizer.encode("0", add_special_tokens=False)
        if len(anchor) != 1 or tokenizer.decode(anchor) != "0":
            raise ValueError("Tokenizer needs a single-token ASCII anchor")
        special = set(tokenizer.all_special_ids)
        tokens = []
        for token_id in range(len(tokenizer)):
            if token_id not in special:
                after_anchor = tokenizer.decode(anchor + [token_id])[1:]
                standalone = tokenizer.decode([token_id])
                tokens.append((token_id, after_anchor, len(after_anchor) > len(standalone)))

        def decode(ids):
            # Byte-level tokenizers can temporarily end in an incomplete UTF-8
            # sequence. The next token completes it; don't feed U+FFFD early.
            return tokenizer.decode(ids).rstrip('\ufffd')

        self.data = TokenEnforcerTokenizerData(tokens, decode, tokenizer.eos_token_id,
                                              use_bitmask=False, vocab_size=len(tokenizer))

    def prepare(self, tools):
        from lmformatenforcer import TokenEnforcer
        from jsonschema import Draft202012Validator
        schema = tool_schema(tools)
        Draft202012Validator.check_schema(schema)
        enforcer = TokenEnforcer(self.data, character_parser(schema))

        def callback(batch_id, input_ids):
            return enforcer.get_allowed_tokens(input_ids.tolist()).allowed_tokens

        receipt = {"mode": FORMAT, "engine": "lm-format-enforcer", "version": "0.11.3",
                   "adapter": "public_core_transformers_v2",
                   "schema_sha256": hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
                   "posthoc_repair": False}
        return callback, schema, receipt
