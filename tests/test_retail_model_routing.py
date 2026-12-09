import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from litellm import ModelResponse
from openai import APIConnectionError

from tau2.agent.retail_routing import ROUTING_METADATA
from tau2.config import RETAIL_RETURN_EXCHANGE_MODEL
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment
from tau2.runner.build import build_agent
from tau2.utils import llm_utils

CONFIGURED_MODEL = "claude-opus-4-5-20251101"
ROUTED_API_MODEL = f"openai/responses/{RETAIL_RETURN_EXCHANGE_MODEL}"
ORDER_ID = "#W1234567"


@pytest.fixture(scope="module")
def retail_environment():
    return get_environment()


@pytest.fixture
def make_agent(monkeypatch, retail_environment):
    def make(*, enabled="1", environment=retail_environment):
        monkeypatch.setenv("TAU2_ROUTE_RETAIL_RETURNS_EXCHANGES", enabled)
        return build_agent(
            "llm_agent",
            environment,
            llm=CONFIGURED_MODEL,
            llm_args={"temperature": 0.4, "max_tokens": 1600},
        )

    return make


def result(model, *, content=None, call=None):
    message = {"role": "assistant", "content": content}
    if call:
        message["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
        ]
    return ModelResponse(
        model=model,
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls" if call else "stop",
                "message": message,
            }
        ],
    )


@pytest.fixture
def model_call(monkeypatch):
    completion = Mock()
    write_trace = Mock()
    monkeypatch.setattr(llm_utils, "completion", completion)
    monkeypatch.setattr(llm_utils, "_write_llm_log", write_trace)
    monkeypatch.setattr(llm_utils, "get_response_cost", lambda _: 0.0)
    return SimpleNamespace(completion=completion, write_trace=write_trace)


def order_history(status="delivered"):
    return [
        UserMessage(role="user", content="Could you look up my order?"),
        AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="lookup",
                    name="get_order_details",
                    arguments={"order_id": ORDER_ID},
                )
            ],
        ),
        ToolMessage(id="lookup", role="tool", content=json.dumps({"status": status})),
    ]


@pytest.mark.parametrize(
    ("customer", "proposal"),
    [
        ("I want to exchange the air purifier for a large one with night mode.", None),
        ("Yes, please go ahead and process the return for the air purifier.", None),
        (
            "Yes, please process the returns for all delivered items. Leave the pending order alone.",
            None,
        ),
        (
            "Yes, go ahead.",
            "Please confirm the air purifier exchange and the card charge.",
        ),
    ],
)
def test_routes_evaluated_retail_turns(make_agent, model_call, customer, proposal):
    agent = make_agent()
    history = order_history()
    if proposal:
        history.append(AssistantMessage(role="assistant", content=proposal))
    model_call.completion.return_value = result(
        RETAIL_RETURN_EXCHANGE_MODEL, content="Please confirm the details."
    )
    reply, _ = agent.generate_next_message(
        UserMessage(role="user", content=customer), agent.get_init_state(history)
    )

    request = model_call.completion.call_args.kwargs
    assert request["model"] == ROUTED_API_MODEL
    assert request["reasoning_effort"] == "none"
    assert request["parallel_tool_calls"] is False
    assert "temperature" not in request
    assert "max_tokens" not in request
    assert reply.raw_data["model"] == RETAIL_RETURN_EXCHANGE_MODEL
    trace = model_call.write_trace.call_args.args[1]
    assert trace["model"] == RETAIL_RETURN_EXCHANGE_MODEL
    assert "fallback_reason" not in trace["metadata"][ROUTING_METADATA]


@pytest.mark.parametrize(
    ("enabled", "status", "customer", "retail"),
    [
        ("1", "delivered", "Can you change my shipping address?", True),
        ("1", "delivered", "I need the tracking number for my return.", True),
        ("1", "delivered", "I don't want to return it.", True),
        ("1", "pending", "I want to exchange my air purifier.", True),
        ("1", "delivered", "I want to return my air purifier.", False),
        ("0", "delivered", "I want to return my air purifier.", True),
        ("", "delivered", "I want to return my air purifier.", True),
    ],
)
def test_uses_configured_model_for_other_turns(
    make_agent, model_call, get_environment, enabled, status, customer, retail
):
    options = {} if retail else {"environment": get_environment()}
    agent = make_agent(enabled=enabled, **options)
    model_call.completion.return_value = result(CONFIGURED_MODEL, content="I can help.")
    agent.generate_next_message(
        UserMessage(role="user", content=customer),
        agent.get_init_state(order_history(status)),
    )
    request = model_call.completion.call_args.kwargs
    assert request["model"] == CONFIGURED_MODEL
    assert request["temperature"] == 0.4
    assert request["max_tokens"] == 1600
    assert "reasoning_effort" not in request
    assert "metadata" not in model_call.write_trace.call_args.args[1]


def test_fallback_keeps_completed_action_and_blocks_replay(make_agent, model_call):
    agent = make_agent()
    exchange = ToolCall(
        id="exchange",
        name="exchange_delivered_order_items",
        arguments={
            "order_id": ORDER_ID,
            "item_ids": ["old-item"],
            "new_item_ids": ["new-item"],
            "payment_method_id": "original-card",
        },
    )
    duplicate = exchange.model_copy(update={"id": "duplicate"})
    model_call.completion.side_effect = [
        result(RETAIL_RETURN_EXCHANGE_MODEL, call=exchange),
        result(RETAIL_RETURN_EXCHANGE_MODEL, content=None),
        result(CONFIGURED_MODEL, call=duplicate),
        result(CONFIGURED_MODEL, content="Your exchange was submitted."),
    ]
    history = order_history() + [
        AssistantMessage(role="assistant", content="Please confirm this exchange.")
    ]
    state = agent.get_init_state(history)
    first, state = agent.generate_next_message(
        UserMessage(role="user", content="Yes, go ahead."), state
    )
    assert first.tool_calls == [exchange]
    completed = ToolMessage(
        id=exchange.id, role="tool", content='{"status":"exchange requested"}'
    )
    reply, state = agent.generate_next_message(completed, state)

    requests = [call.kwargs for call in model_call.completion.call_args_list]
    assert [request["model"] for request in requests] == [
        ROUTED_API_MODEL,
        ROUTED_API_MODEL,
        CONFIGURED_MODEL,
        CONFIGURED_MODEL,
    ]
    assert requests[1]["messages"] == requests[2]["messages"] == requests[3]["messages"]
    assert requests[3]["tool_choice"] == "none"
    assert requests[3]["messages"][-1] == {
        "role": "tool",
        "tool_call_id": exchange.id,
        "content": completed.content,
    }
    assert state.messages.count(completed) == 1
    assert (
        sum(
            len(message.tool_calls or [])
            for message in state.messages
            if isinstance(message, AssistantMessage)
        )
        == 2
    )  # Order lookup and one exchange.
    assert reply.content == "Your exchange was submitted."
    trace = model_call.write_trace.call_args.args[1]
    assert trace["model"] == CONFIGURED_MODEL
    assert trace["metadata"][ROUTING_METADATA] == {
        "configured_model": CONFIGURED_MODEL,
        "requested_model": RETAIL_RETURN_EXCHANGE_MODEL,
        "fallback_reason": "ValueError",
        "duplicate_tool_call_blocked": True,
    }
    assert reply.model_dump()["raw_data"]["trace_metadata"] == trace["metadata"]


def test_provider_failure_uses_configured_model_for_rest_of_customer_turn(
    make_agent, model_call
):
    agent = make_agent()
    lookup = ToolCall(
        id="lookup-product",
        name="get_product_details",
        arguments={"product_id": "purifier"},
    )
    model_call.completion.side_effect = [
        APIConnectionError(request=httpx.Request("POST", "https://example.invalid")),
        result(CONFIGURED_MODEL, call=lookup),
        result(CONFIGURED_MODEL, content="Here is the exchange I found."),
        result(RETAIL_RETURN_EXCHANGE_MODEL, content="Please confirm the exchange."),
    ]
    state = agent.get_init_state(order_history())
    _, state = agent.generate_next_message(
        UserMessage(role="user", content="I want to exchange my air purifier."), state
    )
    reply, state = agent.generate_next_message(
        ToolMessage(id=lookup.id, role="tool", content='{"name":"Air purifier"}'), state
    )
    agent.generate_next_message(
        UserMessage(role="user", content="I want to exchange it for a large one."),
        state,
    )

    assert [call.kwargs["model"] for call in model_call.completion.call_args_list] == [
        ROUTED_API_MODEL,
        CONFIGURED_MODEL,
        CONFIGURED_MODEL,
        ROUTED_API_MODEL,
    ]
    routing = reply.raw_data["trace_metadata"][ROUTING_METADATA]
    assert routing["fallback_reason"] == "APIConnectionError"
