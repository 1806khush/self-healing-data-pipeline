"""
tests/test_graph_state.py

Day 16 — Tests for src/agents/graph_state.py and the LangGraph hello-world.

Test classes
────────────
TestPipelineStateSchema   — TypedDict structure and key coverage
TestMakeInitialState      — make_initial_state() helper
TestStateConstants        — ALL_STATE_KEYS / REQUIRED_INPUT_KEYS / INTER_NODE_KEYS
TestHelloWorldGraph       — 2-node LangGraph compiles, runs, produces correct output
TestHelloWorldEdgeCases   — empty input, state passthrough, multi-hop chains
"""

from __future__ import annotations

import pytest
import pandas as pd

from src.agents.graph_state import (
    PipelineState,
    make_initial_state,
    ALL_STATE_KEYS,
    REQUIRED_INPUT_KEYS,
    INTER_NODE_KEYS,
)


# ─────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_df():
    return pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})


@pytest.fixture
def simple_profile():
    return {"schema": {"expected_columns": ["a", "b"]}}


@pytest.fixture
def initial_state(tiny_df, simple_profile):
    return make_initial_state(tiny_df, simple_profile, batch_id="test_batch_001")


# ─────────────────────────────────────────────────────────────
# Class 1 — PipelineState schema
# ─────────────────────────────────────────────────────────────

class TestPipelineStateSchema:
    """PipelineState TypedDict has the expected keys."""

    def test_pipeline_state_is_type_dict_subclass(self):
        assert issubclass(PipelineState, dict)

    def test_pipeline_state_annotations_contain_batch(self):
        assert "batch" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_profile(self):
        assert "profile" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_monitor_report(self):
        assert "monitor_report" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_diagnosis_report(self):
        assert "diagnosis_report" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_fixer_report(self):
        assert "fixer_report" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_healed_df(self):
        assert "healed_df" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_final_report(self):
        assert "final_report" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_pass_number(self):
        assert "pass_number" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_error(self):
        assert "error" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_batch_id(self):
        assert "batch_id" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_log_dir(self):
        assert "log_dir" in PipelineState.__annotations__

    def test_pipeline_state_annotations_contain_allow_approval_override(self):
        assert "allow_approval_override" in PipelineState.__annotations__

    def test_pipeline_state_is_total_false(self):
        # total=False means no key is required — all are optional
        # TypedDict stores this in __total__
        assert PipelineState.__total__ is False

    def test_all_state_keys_in_annotations(self):
        for key in ALL_STATE_KEYS:
            assert key in PipelineState.__annotations__, f"Missing key: {key}"


# ─────────────────────────────────────────────────────────────
# Class 2 — make_initial_state helper
# ─────────────────────────────────────────────────────────────

class TestMakeInitialState:
    """make_initial_state() returns a fully populated PipelineState."""

    def test_returns_dict(self, tiny_df, simple_profile):
        state = make_initial_state(tiny_df, simple_profile)
        assert isinstance(state, dict)

    def test_batch_is_dataframe(self, initial_state, tiny_df):
        assert isinstance(initial_state["batch"], pd.DataFrame)
        assert len(initial_state["batch"]) == len(tiny_df)

    def test_profile_stored(self, initial_state, simple_profile):
        assert initial_state["profile"] == simple_profile

    def test_batch_id_set_explicitly(self, tiny_df, simple_profile):
        state = make_initial_state(tiny_df, simple_profile, batch_id="my_batch")
        assert state["batch_id"] == "my_batch"

    def test_batch_id_auto_generated_when_none(self, tiny_df, simple_profile):
        state = make_initial_state(tiny_df, simple_profile)
        assert state["batch_id"].startswith("batch_")

    def test_monitor_report_initialised_none(self, initial_state):
        assert initial_state["monitor_report"] is None

    def test_diagnosis_report_initialised_none(self, initial_state):
        assert initial_state["diagnosis_report"] is None

    def test_fixer_report_initialised_none(self, initial_state):
        assert initial_state["fixer_report"] is None

    def test_healed_df_initialised_none(self, initial_state):
        assert initial_state["healed_df"] is None

    def test_final_report_initialised_none(self, initial_state):
        assert initial_state["final_report"] is None

    def test_pass_number_starts_at_one(self, initial_state):
        assert initial_state["pass_number"] == 1

    def test_error_initialised_none(self, initial_state):
        assert initial_state["error"] is None

    def test_log_dir_default_none(self, initial_state):
        assert initial_state["log_dir"] is None

    def test_log_dir_custom(self, tiny_df, simple_profile):
        state = make_initial_state(tiny_df, simple_profile, log_dir="/tmp/logs")
        assert state["log_dir"] == "/tmp/logs"

    def test_allow_approval_override_default_false(self, initial_state):
        assert initial_state["allow_approval_override"] is False

    def test_allow_approval_override_true(self, tiny_df, simple_profile):
        state = make_initial_state(tiny_df, simple_profile,
                                   allow_approval_override=True)
        assert state["allow_approval_override"] is True

    def test_all_state_keys_present(self, initial_state):
        for key in ALL_STATE_KEYS:
            assert key in initial_state, f"Key missing from initial state: {key}"


# ─────────────────────────────────────────────────────────────
# Class 3 — State constants
# ─────────────────────────────────────────────────────────────

class TestStateConstants:
    """Module-level constant tuples are correct."""

    def test_required_input_keys_subset_of_all(self):
        for k in REQUIRED_INPUT_KEYS:
            assert k in ALL_STATE_KEYS

    def test_inter_node_keys_subset_of_all(self):
        for k in INTER_NODE_KEYS:
            assert k in ALL_STATE_KEYS

    def test_required_input_keys_content(self):
        assert "batch" in REQUIRED_INPUT_KEYS
        assert "profile" in REQUIRED_INPUT_KEYS

    def test_inter_node_keys_content(self):
        for k in ("monitor_report", "diagnosis_report", "fixer_report", "healed_df"):
            assert k in INTER_NODE_KEYS

    def test_all_state_keys_no_duplicates(self):
        assert len(ALL_STATE_KEYS) == len(set(ALL_STATE_KEYS))

    def test_all_state_keys_count(self):
        # 5 inputs + 4 inter-node + 1 final + 2 orchestration = 12
        assert len(ALL_STATE_KEYS) == 12


# ─────────────────────────────────────────────────────────────
# Class 4 — Hello-world LangGraph
# ─────────────────────────────────────────────────────────────

class TestHelloWorldGraph:
    """
    A minimal 2-node LangGraph (Greeter → Responder) compiles and runs
    correctly.  This validates the LangGraph install and the basic
    StateGraph → node → edge → compile → invoke pattern used throughout
    Week 3.
    """

    @pytest.fixture
    def hello_graph(self):
        """Build and return a compiled 2-node graph."""
        from typing import TypedDict
        from langgraph.graph import StateGraph, END

        class HelloState(TypedDict, total=False):
            message: str
            response: str
            steps: int

        def greeter_node(state: HelloState) -> HelloState:
            """Node 1: produce a greeting."""
            return {
                "message": "Hello from the Greeter!",
                "steps": state.get("steps", 0) + 1,
            }

        def responder_node(state: HelloState) -> HelloState:
            """Node 2: acknowledge the greeting."""
            return {
                "response": f"Responder received: '{state['message']}'",
                "steps": state.get("steps", 0) + 1,
            }

        graph = StateGraph(HelloState)
        graph.add_node("greeter", greeter_node)
        graph.add_node("responder", responder_node)
        graph.set_entry_point("greeter")
        graph.add_edge("greeter", "responder")
        graph.add_edge("responder", END)
        return graph.compile()

    def test_graph_compiles(self, hello_graph):
        assert hello_graph is not None

    def test_graph_invoke_returns_dict(self, hello_graph):
        result = hello_graph.invoke({})
        assert isinstance(result, dict)

    def test_greeter_node_sets_message(self, hello_graph):
        result = hello_graph.invoke({})
        assert result["message"] == "Hello from the Greeter!"

    def test_responder_node_sets_response(self, hello_graph):
        result = hello_graph.invoke({})
        assert "Responder received:" in result["response"]
        assert "Hello from the Greeter!" in result["response"]

    def test_steps_accumulated_across_nodes(self, hello_graph):
        result = hello_graph.invoke({"steps": 0})
        assert result["steps"] == 2   # greeter +1, responder +1

    def test_initial_state_passes_through(self, hello_graph):
        # LangGraph ONLY preserves keys declared in the TypedDict schema.
        # Extra keys passed to invoke() are silently dropped — this is expected
        # behavior and a key design constraint: ALL fields a node needs must be
        # declared in PipelineState.
        result = hello_graph.invoke({"extra_key": "will_be_dropped"})
        # The declared keys are populated correctly
        assert "message" in result
        assert "response" in result
        # The undeclared key is gone — LangGraph strips it
        assert "extra_key" not in result

    def test_entry_point_is_greeter(self, hello_graph):
        # If entry were responder, message would be unset and response would fail.
        # That it succeeds confirms greeter runs first.
        result = hello_graph.invoke({})
        assert "message" in result


# ─────────────────────────────────────────────────────────────
# Class 5 — Hello-world edge cases
# ─────────────────────────────────────────────────────────────

class TestHelloWorldEdgeCases:
    """Edge cases for LangGraph state handling."""

    @pytest.fixture
    def passthrough_graph(self):
        """A single-node graph that only reads state — never writes."""
        from typing import TypedDict
        from langgraph.graph import StateGraph, END

        class PassState(TypedDict, total=False):
            value: int
            read: bool

        def reader_node(state: PassState) -> PassState:
            return {"read": True}   # does NOT modify "value"

        g = StateGraph(PassState)
        g.add_node("reader", reader_node)
        g.set_entry_point("reader")
        g.add_edge("reader", END)
        return g.compile()

    def test_unmodified_key_preserved(self, passthrough_graph):
        result = passthrough_graph.invoke({"value": 42})
        assert result["value"] == 42

    def test_node_can_add_new_key(self, passthrough_graph):
        result = passthrough_graph.invoke({})
        assert result["read"] is True

    def test_empty_initial_state_ok(self, passthrough_graph):
        result = passthrough_graph.invoke({})
        assert isinstance(result, dict)

    @pytest.fixture
    def counter_graph(self):
        """3-node graph where each node increments a counter — tests chaining."""
        from typing import TypedDict
        from langgraph.graph import StateGraph, END

        class CountState(TypedDict, total=False):
            count: int

        def inc(state: CountState) -> CountState:
            return {"count": state.get("count", 0) + 1}

        g = StateGraph(CountState)
        for name in ("a", "b", "c"):
            g.add_node(name, inc)
        g.set_entry_point("a")
        g.add_edge("a", "b")
        g.add_edge("b", "c")
        g.add_edge("c", END)
        return g.compile()

    def test_three_node_chain_increments_three_times(self, counter_graph):
        result = counter_graph.invoke({"count": 0})
        assert result["count"] == 3

    def test_three_node_chain_from_nonzero(self, counter_graph):
        result = counter_graph.invoke({"count": 10})
        assert result["count"] == 13
