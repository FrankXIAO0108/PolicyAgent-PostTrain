import json
from types import SimpleNamespace

import pytest

from contracts.model_loading import load_model_config


def test_new_saved_rope_is_not_silently_ignored_by_older_loader(tmp_path):
    raw = {"model_type": "qwen3", "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}}
    p = tmp_path / "config.json"
    p.write_text(json.dumps(raw))
    before = p.read_bytes()
    factory = SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(rope_theta=10000.0))
    config, receipt = load_model_config(tmp_path, factory)
    assert config.rope_theta == 5000000 and receipt["compatibility_applied"]
    assert receipt["loader_default_rope_theta"] == 10000.0 and p.read_bytes() == before


@pytest.mark.parametrize("saved", [{"rope_type": "yarn", "rope_theta": 5000000}, {"rope_type": "default", "rope_theta": -1}])
def test_unknown_or_invalid_migration_is_blocked(tmp_path, saved):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "rope_parameters": saved}))
    with pytest.raises(ValueError):
        load_model_config(tmp_path, SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(rope_theta=10000)))


def test_native_new_config_is_preserved(tmp_path):
    saved = {"rope_type": "default", "rope_theta": 5000000}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "rope_parameters": saved}))
    _, receipt = load_model_config(tmp_path, SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(rope_parameters=saved)))
    assert not receipt["compatibility_applied"] and receipt["effective_rope_theta"] == 5000000
