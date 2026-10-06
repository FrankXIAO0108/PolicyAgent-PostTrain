"""Validate structured read observations against the pinned public tool contract."""
from pydantic import ValidationError
from tau2.domains.retail.data_model import Order, Product, User, Variant


READ_RESPONSES = {
    "get_order_details": (Order, "order_id"),
    "get_user_details": (User, "user_id"),
    "get_product_details": (Product, "product_id"),
    "get_item_details": (Variant, "item_id"),
}


def validate_read_response(call, result):
    """An invalid success is a read error, never evidence that an entity is absent.

    Keep valid/error responses verbatim. Do not repair data, retry a tool, or inspect
    private environment state. The caller preserves the unmodified observation.
    """
    contract = READ_RESPONSES.get(call.name)
    if contract is None or result.error:
        return result
    schema, identifier = contract
    try:
        value = schema.model_validate_json(result.content or "", strict=True)
        if getattr(value, identifier) != call.arguments.get(identifier):
            raise ValueError("Entity mismatch")
    except (ValidationError, ValueError, TypeError):
        return result.model_copy(update={
            "error": True,
            "content": (
                f"Invalid or empty response from {call.name}; no entity facts were established. "
                "You may retry this read within the session's retry budget. "
                "Do not infer that the entity is missing."
            ),
        })
    return result
