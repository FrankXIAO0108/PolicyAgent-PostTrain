from copy import deepcopy

import pytest

from src.training.run_retail_agentic_grpo import uses_bound_artifacts, validate_model_loading


def config():
    return {'reward': {}, 'execution_mode': 'ROLLOUT_DIAGNOSTIC', 'precision': 'bf16',
            'quantization': {'enabled': False}, 'grpo': {'use_vllm': False},
            'generation_safety': {'mode': 'eos_finished_rows_v1'},
            'model_loading': {'mode': 'qwen3_bf16_inference_v1'}}


def test_saved_compatibility_is_opt_in_and_reward_independent():
    old = config()
    new = deepcopy(old)
    new['model_loading']['artifact_compatibility'] = 'saved_qwen3_v1'
    assert not uses_bound_artifacts(old)
    assert uses_bound_artifacts(new)
    assert validate_model_loading(new) == validate_model_loading(old)
    assert new['reward'] == old['reward']


def test_bad_compatibility_and_quantization_are_rejected():
    value=config()
    value['model_loading']['artifact_compatibility']='unknown'
    with pytest.raises(ValueError):
        validate_model_loading(value)
    value['model_loading']['artifact_compatibility']='saved_qwen3_v1'
    value['quantization']['enabled']=True
    with pytest.raises(ValueError):
        validate_model_loading(value)


def test_inference_only_mode_cannot_be_used_for_updates():
    value=config()
    value['model_loading']['artifact_compatibility']='saved_qwen3_v1'
    value['execution_mode']='OPTIMIZE'
    with pytest.raises(ValueError, match='diagnostic-only'):
        validate_model_loading(value)
