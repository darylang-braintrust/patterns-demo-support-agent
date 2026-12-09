"""Recognize the retail return and exchange turns supported by model routing."""

import json
import re

from tau2.data_model.message import (
    APICompatibleMessage,
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

ROUTING_METADATA = "tau2_model_routing"
_RETURN_OR_EXCHANGE = re.compile(r"\b(?:returns?|exchange)\b", re.IGNORECASE)
_ACTION_REQUEST = re.compile(
    r"(?<!don't )(?<!do not )(?<!not )(?<!no longer )"
    r"\b(?:(?:want|need|like|able) to|(?:can|could|may) (?:i|we|you)|"
    r"please|help me|go ahead and|process (?:the |my )?)\s*"
    r"(?:return(?:s)?|exchange)\b|^\s*(?:return|exchange)\b",
    re.IGNORECASE,
)
_APPROVAL = re.compile(r"^\s*(?:yes\b|go ahead\b|please proceed\b)", re.IGNORECASE)
_CONFIRMATION_REQUEST = re.compile(
    r"\b(?:confirm|proceed|go ahead|reply yes)\b", re.IGNORECASE
)
_ORDER_ID = re.compile(r"#?\bW\d{7}\b", re.IGNORECASE)
_DELIVERED_ACTIONS = {
    "return_delivered_order_items": "return requested",
    "exchange_delivered_order_items": "exchange requested",
}
_WRITE_TOOLS = {
    *_DELIVERED_ACTIONS,
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "transfer_to_human_agents",
}


def _successful_tools(
    history: list[APICompatibleMessage],
) -> list[tuple[ToolCall, ToolMessage]]:
    calls = {
        call.id: call
        for message in history
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls or []
    }
    return [
        (calls[message.id], message)
        for message in history
        if isinstance(message, ToolMessage)
        and message.id in calls
        and not message.error
        and message.execution_status == "executed"
    ]


def _request_text(history: list[APICompatibleMessage], user_index: int) -> str:
    customer = history[user_index]
    assert isinstance(customer, UserMessage)
    text = customer.content or ""
    if not _APPROVAL.match(text):
        return text

    # A short approval inherits the immediately preceding return or exchange proposal.
    for message in reversed(history[:user_index]):
        if isinstance(message, UserMessage):
            break
        if isinstance(message, AssistantMessage) and message.has_text_content():
            proposal = message.content or ""
            action = _RETURN_OR_EXCHANGE.search(proposal)
            if action and _CONFIRMATION_REQUEST.search(proposal):
                return f"go ahead and {action[0]}. {proposal} {text}"
            break
    return text


def is_delivered_return_or_exchange(
    history: list[APICompatibleMessage], user_index: int
) -> bool:
    """Match a customer request or approval backed by an observed delivered order."""
    text = _request_text(history, user_index)
    if not _ACTION_REQUEST.search(text):
        return False

    order_ids = {order.upper().lstrip("#") for order in _ORDER_ID.findall(text)}
    order_statuses = {}
    for call, result in _successful_tools(history):
        order_id = call.arguments.get("order_id")
        if not isinstance(order_id, str):
            continue
        order_id = order_id.upper().lstrip("#")
        if call.name in _DELIVERED_ACTIONS:
            order_statuses[order_id] = _DELIVERED_ACTIONS[call.name]
        elif call.name == "get_order_details":
            try:
                order = json.loads(result.content or "")
            except ValueError:
                continue
            if isinstance(order, dict):
                order_statuses[order_id] = order.get("status")

    if any(
        status == "delivered" and (not order_ids or order_id in order_ids)
        for order_id, status in order_statuses.items()
    ):
        return True

    # Keep the follow-up on the route after the order's status changes.
    return any(
        call.name in _DELIVERED_ACTIONS
        for call, _ in _successful_tools(history[user_index:])
    )


def repeats_completed_write(
    reply: AssistantMessage, history: list[APICompatibleMessage], user_index: int
) -> bool:
    """Reject a repeated mutation before the orchestrator receives the reply."""
    completed = _successful_tools(history[user_index:])
    for call in reply.tool_calls or []:
        if call.name not in _WRITE_TOOLS:
            continue
        for previous, _ in completed:
            if call.name == previous.name and call.arguments == previous.arguments:
                return True
            if (
                call.name in _DELIVERED_ACTIONS
                and previous.name in _DELIVERED_ACTIONS
                and call.arguments.get("order_id") == previous.arguments.get("order_id")
            ):
                return True
    return False
