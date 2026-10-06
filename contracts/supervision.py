"""Message-level supervision shared by release normalization and SFT tokenization."""


def message_loss_masks(messages):
    selective = any(m.get("role") == "assistant" and m.get("loss_mask") == 0 for m in messages)
    masks = []
    for message in messages:
        role = message.get("role")
        if role not in {"assistant", "user", "tool", "system"}:
            raise ValueError("Unsupported role in supervision metadata")
        if selective and role == "assistant" and "loss_mask" not in message:
            raise ValueError("Selective supervision requires a mask for every assistant message")
        value = message.get("loss_mask", int(role == "assistant"))
        if type(value) is not int or value not in {0, 1}:
            raise ValueError("loss_mask must be the integer 0 or 1")
        if value and role != "assistant":
            raise ValueError("Only assistant messages may be supervised")
        masks.append(value)
    return masks
