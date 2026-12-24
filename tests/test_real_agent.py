"""End-to-end through a real MAF Agent, no credentials: a scripted chat client
asks for a tool call, MAF's own function-invocation loop runs the middleware, and
the tests check what the tool, the model and the caller each see.

Skipped when agent_framework is not installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("agent_framework")

from agent_framework import (  # noqa: E402
    Agent,
    BaseChatClient,
    ChatMiddlewareLayer,
    ChatResponse,
    Content,
    FunctionInvocationLayer,
    Message,
    ResponseStream,
    tool,
)

from vsl_core.constructs import Invariant, PreNode  # noqa: E402
from vsl_core.exceptions import InvariantViolation  # noqa: E402
from vsl_core.ledger import VerbaLedger  # noqa: E402
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate  # noqa: E402
from agent_framework import MiddlewareFailure  # noqa: E402

from vsl_maf import MAFAdapter, VSLFunctionMiddleware, VSLGateDenied, tool_arguments  # noqa: E402

PURCHASE_LIMIT = 1000.0


class ScriptedClient(FunctionInvocationLayer, ChatMiddlewareLayer, BaseChatClient):
    """Asks for approve_purchase(amount) once, then reports what came back. The
    layer order is the one MAF's own clients use."""

    def __init__(self, amount: float):
        super().__init__()
        self.amount = amount
        self.tool_results: list = []
        self.model_calls = 0

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        async def response():
            return self._response(messages)

        if stream:
            async def updates():
                for update in self._response(messages).to_updates():
                    yield update

            return ResponseStream(updates(), finalizer=ChatResponse.from_updates)
        return response()

    def _response(self, messages):
        self.model_calls += 1
        results = [c for c in messages[-1].contents if c.type == "function_result"]
        if results:
            self.tool_results.extend(results)
            return ChatResponse(messages=[Message(role="assistant", contents=["done"])])
        call = Content.from_function_call(call_id="c1", name="approve_purchase", arguments={"amount": self.amount})
        return ChatResponse(messages=[Message(role="assistant", contents=[call])])


def _agent(amount: float, on_denial="abort", ledger: VerbaLedger | None = None):
    executed: list[float] = []

    @tool(approval_mode="never_require")
    def approve_purchase(amount: float) -> str:
        executed.append(amount)
        return f"APPROVED {amount}"

    async def headroom(candidate) -> GammaEstimate:
        amount = float(candidate.get("amount", 0.0))
        estimate = GammaEstimate(gamma_hat=PURCHASE_LIMIT / amount if amount > 0 else 0.0)
        if ledger is not None:
            ledger.write_gate_decision(
                identity_key="purchase-agent",
                primitive_name="purchase-within-limit",
                estimate=estimate,
                gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
            )
        return estimate

    gate = MAFAdapter(identity_key="purchase-agent").compile_pre_node(
        PreNode(
            name="purchase-within-limit",
            description="Purchases stay comfortably inside the limit.",
            monitor=headroom,
        )
    )
    client = ScriptedClient(amount)
    agent = Agent(
        client=client,
        tools=approve_purchase,
        middleware=[VSLFunctionMiddleware(gate, candidate_input_fn=tool_arguments, function_name="approve_purchase", on_denial=on_denial)],
    )
    return agent, client, executed


async def test_allowed_call_runs_the_tool():
    agent, client, executed = _agent(250.0)
    result = await agent.run("buy")
    assert executed == [250.0]
    assert result.text == "done"
    assert client.tool_results[0].result == "APPROVED 250.0"


async def test_denied_call_aborts_the_run_and_never_runs_the_tool():
    agent, client, executed = _agent(5000.0)
    with pytest.raises(VSLGateDenied) as info:
        await agent.run("buy")
    assert executed == []
    assert client.model_calls == 1  # the model was never handed a result to carry on from
    assert info.value.denial.identity_key == "purchase-agent"
    assert info.value.function_name == "approve_purchase"


async def test_return_to_model_hands_the_model_an_error_and_the_run_continues():
    agent, client, executed = _agent(5000.0, on_denial="return_to_model")
    result = await agent.run("buy")
    assert executed == []
    assert result.text == "done"
    assert client.tool_results and client.tool_results[0].exception is not None


async def test_gate_decisions_are_recorded_by_the_application():
    ledger = VerbaLedger()
    agent, _, _ = _agent(250.0, ledger=ledger)
    await agent.run("buy")
    agent, _, _ = _agent(5000.0, ledger=ledger)
    with pytest.raises(VSLGateDenied):
        await agent.run("buy")
    payloads = [e.payload for e in ledger.store.all_entries()]
    assert [p["allowed"] for p in payloads] == [True, False]
    assert all(p["primitive_name"] == "purchase-within-limit" for p in payloads)
    assert ledger.verify_integrity()


@pytest.mark.parametrize("amount, expected_executed", [(250.0, [250.0]), (5000.0, [])])
async def test_ledger_shows_the_gate_held_before_the_tool(amount, expected_executed):
    from vsl_core.ledger import Enforcement

    ledger = VerbaLedger()
    decision_id = f"purchase-{amount}"
    instance_id = "purchase-instance"
    executed: list[float] = []

    @tool(approval_mode="never_require")
    def approve_purchase(amount: float) -> str:
        executed.append(amount)
        ledger.write_action(identity_key="purchase-agent", instance_id=instance_id,
                            action_name="approve_purchase", decision_id=decision_id)
        return "APPROVED"

    async def headroom(candidate) -> GammaEstimate:
        value = float(candidate.get("amount", 0.0))
        estimate = GammaEstimate(gamma_hat=PURCHASE_LIMIT / value if value > 0 else 0.0)
        ledger.write_gate_decision(identity_key="purchase-agent", primitive_name="purchase-within-limit",
                                   estimate=estimate, gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
                                   decision_id=decision_id, instance_id=instance_id)
        return estimate

    gate = MAFAdapter(identity_key="purchase-agent").compile_pre_node(
        PreNode(name="purchase-within-limit", description="d", monitor=headroom)
    )
    agent = Agent(client=ScriptedClient(amount), tools=approve_purchase,
                  middleware=[VSLFunctionMiddleware(gate, candidate_input_fn=tool_arguments)])
    if expected_executed:
        await agent.run("buy")
    else:
        with pytest.raises(VSLGateDenied):
            await agent.run("buy")
    assert executed == expected_executed
    assert ledger.enforcement(decision_id) == Enforcement.BEFORE_ACTION
    assert all(entry.identity_key == "purchase-agent" and entry.instance_id == instance_id
               and entry.decision_id == decision_id for entry in ledger.store.all_entries())


def test_compiling_gates_without_a_basis_warns_about_nothing():
    import warnings

    async def rule(_candidate) -> bool:
        return True

    async def monitor(_candidate) -> GammaEstimate:
        return GammaEstimate(gamma_hat=2.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MAFAdapter().compile_invariant(Invariant(name="i", description="d", rule=rule))
        MAFAdapter().compile_pre_node(PreNode(name="p", description="d", monitor=monitor))


async def test_middleware_list_order_is_gate_order_and_the_first_denial_wins():
    """Pins MAF Python's behaviour the README describes (registration order); if a
    release changes it, this test says so. (MAF for .NET runs them the other way.)"""
    order: list[str] = []

    def recording(name, inner):
        async def gate(candidate):
            order.append(name)
            await inner(candidate)
        return gate

    async def under_cap(candidate) -> bool:
        return float(candidate.get("amount", 0.0)) <= PURCHASE_LIMIT

    cap = MAFAdapter().compile_invariant(Invariant(name="cap", description="d", rule=under_cap))

    async def always_passes(_candidate) -> bool:
        return True

    other = MAFAdapter().compile_invariant(Invariant(name="other", description="d", rule=always_passes))

    @tool(approval_mode="never_require")
    def approve_purchase(amount: float) -> str:
        return "APPROVED"

    agent = Agent(client=ScriptedClient(5000.0), tools=approve_purchase, middleware=[
        VSLFunctionMiddleware(recording("cap", cap), candidate_input_fn=tool_arguments),
        VSLFunctionMiddleware(recording("other", other), candidate_input_fn=tool_arguments),
    ])
    with pytest.raises(VSLGateDenied):
        await agent.run("buy")
    assert order == ["cap"]


async def test_invariant_denial_reaches_the_caller_as_its_specific_type():
    executed: list = []

    @tool(approval_mode="never_require")
    def approve_purchase(amount: float) -> str:
        executed.append(amount)
        return "APPROVED"

    async def under_cap(candidate) -> bool:
        return float(candidate.get("amount", 0.0)) <= PURCHASE_LIMIT

    gate = MAFAdapter().compile_invariant(
        Invariant(name="purchase-hard-cap", description="Never above the cap.", rule=under_cap)
    )
    agent = Agent(client=ScriptedClient(5000.0), tools=approve_purchase,
                  middleware=[VSLFunctionMiddleware(gate, candidate_input_fn=tool_arguments)])
    with pytest.raises(VSLGateDenied) as info:
        await agent.run("buy")
    assert isinstance(info.value.denial, InvariantViolation)
    assert executed == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mode", ["abort", "return_to_model"])
@pytest.mark.parametrize("case", ["invalid_rule", "invalid_gamma", "denial"])
async def test_real_agent_blocks_invalid_evaluations_and_denials(stream, mode, case):
    executed: list[float] = []

    @tool(approval_mode="never_require")
    def approve_purchase(amount: float) -> str:
        executed.append(amount)
        return "APPROVED"

    async def rule(_):
        return "false" if case == "invalid_rule" else False

    async def monitor(_):
        return GammaEstimate(gamma_hat=float("nan"))

    adapter = MAFAdapter()
    if case == "invalid_gamma":
        gate = adapter.compile_pre_node(PreNode(name="budget", description="d", monitor=monitor))
    else:
        gate = adapter.compile_invariant(Invariant(name="cap", description="d", rule=rule))

    client = ScriptedClient(100.0)
    agent = Agent(client=client, tools=approve_purchase,
                  middleware=[VSLFunctionMiddleware(gate, candidate_input_fn=tool_arguments, on_denial=mode)])

    async def run():
        if stream:
            async for _ in agent.run("buy", stream=True):
                pass
        else:
            await agent.run("buy")

    if mode == "abort":
        with pytest.raises(MiddlewareFailure) as info:
            await run()
        if case == "denial":
            assert isinstance(info.value, VSLGateDenied)
            assert isinstance(info.value.denial, InvariantViolation)
            assert info.value.__cause__ is info.value.denial
        else:
            assert not isinstance(info.value, VSLGateDenied)
            assert isinstance(info.value.__cause__, TypeError if case == "invalid_rule" else ValueError)
        assert client.model_calls == 1
    else:
        await run()
        assert client.tool_results and client.tool_results[0].exception is not None
    assert executed == []


async def test_streaming_allowed_call_runs_the_tool():
    agent, client, executed = _agent(250.0)
    async for _ in agent.run("buy", stream=True):
        pass
    assert executed == [250.0]
    assert client.tool_results[0].result == "APPROVED 250.0"
