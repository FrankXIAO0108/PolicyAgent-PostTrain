"""Shared exact-consent semantics for legacy tool sessions and persistent cases."""
EXACT_CONFIRMATIONS = frozenset({"yes", "yes.", "yes!", "是", "是的", "确认", "同意"})


def is_exact_confirmation(text):
    return isinstance(text, str) and text.strip().lower() in EXACT_CONFIRMATIONS
