from scripts.run_format_pair import classify


def test_native_handoff_is_not_a_json_failure():
    result=classify('YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON.', True, {})
    assert result['format_valid'] and result['category']=='NATIVE_TEXT'


def test_bad_tool_markup_is_not_reclassified_as_text():
    assert not classify('<tool_call>{"name":"x","arguments":{}</tool_call>', True, {})['format_valid']


def test_token_budget_is_not_a_complete_response():
    assert classify('hello', False, {})['category']=='TOKEN_BUDGET_EXHAUSTED'
