"""The matching rule, one scenario per test.

Each scenario is a sequence of calls a harness could make; the assertions are
on the shape of the graph that results.
"""

from __future__ import annotations

import pytest

from skycap.graph import CallInfo, MessageGraph

SYS = {"role": "system", "content": "You are terse."}
SEARCH = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
EDIT = [{"type": "function", "function": {"name": "edit", "parameters": {}}}]


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant(text: str, **extra) -> dict:
    return {"role": "assistant", "content": text, **extra}


class Harness:
    """Drives a graph the way a harness drives a server: one call at a time."""

    def __init__(self) -> None:
        self.graph = MessageGraph()
        self.clock = 0.0

    def call(
        self,
        messages,
        reply,
        *,
        tools=None,
        model="policy",
        match_json_arguments: bool = True,
        **sampling,
    ):
        self.clock += 1.0
        info = CallInfo(t_start=self.clock, t_end=self.clock + 0.5, model=model, sampling=sampling)
        return self.graph.commit_text(
            messages,
            reply,
            tools=tools,
            model=model,
            call=info,
            match_json_arguments=match_json_arguments,
        )

    def shape(self) -> list[tuple[int | None, str, str]]:
        """``(parent, author, content)`` per node, in creation order."""
        return [(n.parent, n.author, n.message.get("content")) for n in self.graph]


def test_next_turn_extends_the_path() -> None:
    h = Harness()
    h.call([user("q1")], assistant("a1"))
    turn = h.call([user("q1"), assistant("a1"), user("q2")], assistant("a2"))

    assert turn.matched == 2
    assert h.shape() == [
        (None, "client", "q1"),
        (0, "model", "a1"),
        (1, "client", "q2"),
        (2, "model", "a2"),
    ]
    assert h.graph.paths() == [[0, 1, 2, 3]]


def test_identical_reply_is_one_node_with_two_calls() -> None:
    h = Harness()
    first = h.call([user("q")], assistant("a"))
    second = h.call([user("q")], assistant("a"))

    assert len(h.graph) == 2
    assert second.output == first.output
    assert not second.output_created
    assert second.created == ()
    assert len(h.graph.nodes[first.output].calls) == 2


def test_different_reply_forks() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"))
    h.call([user("q")], assistant("b"))

    assert h.shape() == [(None, "client", "q"), (0, "model", "a"), (0, "model", "b")]
    assert h.graph.branch_points() == [0]
    assert h.graph.paths() == [[0, 1], [0, 2]]


def test_same_reply_under_different_sampling_is_two_samples() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), top_p=1.0)
    h.call([user("q")], assistant("a"), top_p=0.9)

    assert h.shape() == [(None, "client", "q"), (0, "model", "a"), (0, "model", "a")]


def test_replaying_a_sampled_reply_without_its_sampling_params_does_not_branch() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), top_p=1.0)
    turn = h.call([user("q"), assistant("a"), user("q2")], assistant("b"))

    assert turn.matched == 2
    assert h.shape() == [
        (None, "client", "q"),
        (0, "model", "a"),
        (1, "client", "q2"),
        (2, "model", "b"),
    ]
    assert h.graph.branch_points() == []


def test_non_support_sampling_params_do_not_split_nodes() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), max_tokens=10)
    h.call([user("q")], assistant("a"), max_tokens=20)

    assert len(h.graph) == 2


def test_history_continues_from_the_most_recent_matching_sample() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), top_p=1.0)
    h.call([user("q")], assistant("a"), top_p=0.9)
    turn = h.call([user("q"), assistant("a"), user("next")], assistant("done"))

    assert turn.matched == 2
    assert h.graph.nodes[turn.input_leaf].parent == 2


def test_the_sibling_not_picked_is_shadowed_but_still_trains() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), top_p=1.0)
    h.call([user("q")], assistant("a"), top_p=0.9)

    assert h.graph.shadowed_by(1) == 2
    assert h.graph.shadowed_by(2) is None
    assert h.graph.paths() == [[0, 1], [0, 2]]


def test_a_later_client_copy_is_preferred_over_a_model_sibling() -> None:
    # A trajectory goes on from its newest branch, e.g. the client twins a token-mode full render stores.
    graph = MessageGraph()
    root, _ = graph.add(
        None, role="user", author="client", message=user("q"), match_hash="q", delta_hash="q", created_at=0.0
    )
    sample, _ = graph.add(
        root.id,
        role="assistant",
        author="model",
        message=assistant("a"),
        match_hash="a",
        delta_hash="a/model",
        created_at=1.0,
    )
    copy, _ = graph.add(
        root.id,
        role="assistant",
        author="client",
        message=assistant("a"),
        match_hash="a",
        delta_hash="a/client",
        created_at=2.0,
    )

    assert graph.match(["q", "a"]) == [root.id, copy.id]
    assert graph.shadowed_by(sample.id) == copy.id
    assert graph.shadowed_by(copy.id) is None


def test_with_no_model_sibling_the_latest_client_one_is_picked() -> None:
    graph = MessageGraph()
    first, _ = graph.add(
        None, role="user", author="client", message=user("q"), match_hash="q", delta_hash="q1", created_at=0.0
    )
    second, _ = graph.add(
        None, role="user", author="client", message=user("q"), match_hash="q", delta_hash="q2", created_at=1.0
    )

    assert graph.match(["q"]) == [second.id]
    assert graph.shadowed_by(first.id) == second.id


def test_repaired_reply_forks_as_client_authored() -> None:
    h = Harness()
    h.call([user("how many retries?")], assistant("four"))
    h.call([user("how many retries?"), assistant("three"), user("ok")], assistant("noted"))

    assert h.shape() == [
        (None, "client", "how many retries?"),
        (0, "model", "four"),
        (0, "client", "three"),
        (2, "client", "ok"),
        (3, "model", "noted"),
    ]


def test_harness_written_message_never_absorbs_an_equal_sample() -> None:
    h = Harness()
    h.call([user("q"), assistant("x"), user("again")], assistant("y"))
    h.call([user("q")], assistant("x"))

    x_nodes = [n for n in h.graph if n.message.get("content") == "x"]
    assert [(n.parent, n.author) for n in x_nodes] == [(0, "client"), (0, "model")]
    assert x_nodes[0].calls == []
    assert len(x_nodes[1].calls) == 1


def test_compaction_forks_at_the_last_unchanged_message() -> None:
    h = Harness()
    h.call([SYS, user("task")], assistant("step1"))
    h.call([SYS, user("task"), assistant("step1"), user("summarize")], assistant("summary"))
    h.call([SYS, user("summary"), user("continue")], assistant("step2"))

    assert h.graph.roots() == [0]
    assert h.graph.children(0) == [1, 5]
    assert [h.graph.nodes[i].message["content"] for i in h.graph.paths()[1]] == [
        "You are terse.",
        "summary",
        "continue",
        "step2",
    ]
    summaries = [(n.author, n.role) for n in h.graph if n.message.get("content") == "summary"]
    assert summaries == [("model", "assistant"), ("client", "user")]


def test_subagent_with_its_own_system_prompt_is_a_new_root() -> None:
    h = Harness()
    h.call([SYS, user("task")], assistant("delegating"))
    h.call([{"role": "system", "content": "You are a searcher."}, user("find x")], assistant("found"))

    assert h.graph.roots() == [0, 3]
    assert h.graph.branch_points() == []


def test_subagent_sharing_the_prefix_forks_under_it() -> None:
    h = Harness()
    h.call([SYS, user("task")], assistant("plan"))
    h.call([SYS, user("task"), assistant("plan"), user("subtask A")], assistant("A done"))
    h.call([SYS, user("task"), assistant("plan"), user("subtask B")], assistant("B done"))

    assert h.graph.branch_points() == [2]
    assert len(h.graph.paths()) == 2


def test_stripped_reasoning_forks_as_client_authored() -> None:
    h = Harness()
    sampled = assistant("answer", reasoning_content="let me think")
    h.call([user("q")], sampled)
    h.call([user("q"), assistant("answer"), user("more")], assistant("more answer"))

    assert h.shape() == [
        (None, "client", "q"),
        (0, "model", "answer"),
        (0, "client", "answer"),
        (2, "client", "more"),
        (3, "model", "more answer"),
    ]


def test_absent_null_and_empty_are_the_same_message() -> None:
    h = Harness()
    h.call([user("q")], assistant("a", refusal=None, annotations=[], tool_calls=None))
    turn = h.call([user("q"), assistant("a"), user("next")], assistant("b"))

    assert turn.matched == 2


def test_text_mode_keeps_provider_specific_fields_in_message_identity() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"))
    turn = h.call(
        [user("q"), assistant("a", provider_specific_fields={"response_id": "resp_1"}), user("next")],
        assistant("b"),
    )

    assert turn.matched == 1
    assert h.graph.branch_points() == [0]


def test_empty_content_is_not_absent_content() -> None:
    h = Harness()
    h.call([user("q")], assistant(""))
    turn = h.call([user("q"), {"role": "assistant"}, user("next")], assistant("b"))

    assert turn.matched == 1


def test_changed_tool_set_starts_a_new_root() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), tools=SEARCH)
    h.call([user("q")], assistant("a"), tools=SEARCH + EDIT)

    assert h.graph.roots() == [0, 2]
    assert len(h.graph.tools) == 2


def test_tool_change_midway_duplicates_the_prefix_as_client() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), tools=SEARCH)
    h.call([user("q"), assistant("a"), user("edit it")], assistant("edited"), tools=SEARCH + EDIT)

    assert h.shape() == [
        (None, "client", "q"),
        (0, "model", "a"),
        (None, "client", "q"),
        (2, "client", "a"),
        (3, "client", "edit it"),
        (4, "model", "edited"),
    ]


def test_each_call_names_the_tool_set_it_was_made_with() -> None:
    h = Harness()
    first = h.call([user("q")], assistant("a"), tools=SEARCH)
    second = h.call([user("q"), assistant("a"), user("edit it")], assistant("edited"), tools=SEARCH + EDIT)
    plain = h.call([user("hi")], assistant("hello"))

    (first_call,) = h.graph.nodes[first.output].calls
    (second_call,) = h.graph.nodes[second.output].calls
    assert h.graph.tools[first_call.tools] == SEARCH
    assert h.graph.tools[second_call.tools] == SEARCH + EDIT
    assert h.graph.nodes[plain.output].calls[0].tools is None


def test_changed_model_starts_a_new_root() -> None:
    h = Harness()
    h.call([user("q")], assistant("a"), model="large")
    h.call([user("q")], assistant("a"), model="small")

    assert h.graph.roots() == [0, 2]


def test_tools_are_stored_once() -> None:
    h = Harness()
    h.call([user("q1")], assistant("a1"), tools=SEARCH)
    h.call([user("q1"), assistant("a1"), user("q2")], assistant("a2"), tools=SEARCH)

    assert list(h.graph.tools.values()) == [SEARCH]


def test_call_info_is_recorded_on_the_reply() -> None:
    h = Harness()
    turn = h.call([user("q")], assistant("a"), temperature=0.7)

    (info,) = h.graph.nodes[turn.output].calls
    assert info.model == "policy"
    assert info.sampling == {"temperature": 0.7}
    assert h.graph.nodes[turn.output].created_at == info.t_end


def test_add_rejects_an_unknown_parent() -> None:
    graph = MessageGraph()
    with pytest.raises(KeyError):
        graph.add(7, role="user", author="client", message=user("q"), match_hash="m", delta_hash="m", created_at=0.0)


def _tool_reply(arguments: str, *, content: str | None = None, flat: bool = False, **extra) -> dict:
    call = (
        {"id": "1", "name": "search", "arguments": arguments}
        if flat
        else {"id": "1", "type": "function", "function": {"name": "search", "arguments": arguments}}
    )
    msg: dict = {"role": "assistant", "tool_calls": [call], **extra}
    if content is not None:
        msg["content"] = content
    return msg


def _assert_all_match_hashes_valid(graph: MessageGraph, *, tools=None, model: str | None = "policy") -> None:
    from skycap.hashing import MatchKey, tools_hash

    key = MatchKey.text(tools_hash(tools), model)
    for node in graph:
        assert key(node.message) == node.match_hash, f"node {node.id} match_hash mismatch"


@pytest.mark.parametrize(
    "enabled, original, replay, expected_matched",
    [
        # Order-preserving whitespace and Unicode escape normalization.
        (True, '{"x": 1, "y": 2}', '{"x":1,"y":2}', 2),
        (False, '{"x": 1, "y": 2}', '{"x":1,"y":2}', 1),
        (True, '{"a": "\\u4e2d\\u6587"}', '{"a":"中文"}', 2),
        # Lone UTF-16 surrogate must stay ASCII-safe and never crash orjson.
        (True, '{"a": "\\ud800"}', '{"a":"\\ud800"}', 2),
        # Key reordering (top-level and nested) MUST fork because templates iterate dicts in order.
        (True, '{"x": 1, "y": 2}', '{"y":2,"x":1}', 1),
        (True, '{"o": {"x": 1, "y": 2}}', '{"o":{"y":2,"x":1}}', 1),
        # Numeric and boolean types must never collide.
        (True, '{"x": 1}', '{"x": 1.0}', 1),
        (True, '{"x": 1}', '{"x": true}', 1),
        (True, '{"x": 1.0}', '{"x": true}', 1),
        (True, '{"x": -0.0}', '{"x": 0.0}', 1),
        (True, '{"x": -0.0}', '{"x": 0}', 1),
        # Arbitrary-precision integers above 2^53 and u64::MAX stay distinct.
        (True, '{"x": 9007199254740993}', '{"x":9007199254740992}', 1),
        (True, '{"x": 18446744073709551617}', '{"x":18446744073709551616}', 1),
        (True, '{"x": 18446744073709551617}', '{"x":18446744073709551617}', 2),
        # Duplicate keys (top-level and nested) are rejected from normalization.
        (True, '{"a": 1, "a": 2}', '{"a":2}', 1),
        (True, '{"o": {"a": 1, "a": 2}}', '{"o":{"a":2}}', 1),
        # Non-standard constants and overflow-to-infinity are rejected.
        (True, '{"a": NaN}', '{"a":NaN}', 1),
        (True, '{"a": Infinity}', '{"a":Infinity}', 1),
        (True, '{"a": -Infinity}', '{"a":-Infinity}', 1),
        (True, '{"a": 1e999}', '{"a":1e999}', 1),
        # Non-dict and malformed JSON stay exact-only.
        (True, "[1, 2]", "[1,2]", 1),
        (True, " 42 ", "42", 1),
        (True, " null ", "null", 1),
        (True, '{"x":', '{"x": ', 1),
    ],
)
def test_text_mode_json_argument_fallback_matching(
    enabled: bool, original: str, replay: str, expected_matched: int
) -> None:
    h = Harness()
    sent = _tool_reply(original)
    h.call([user("q")], sent, match_json_arguments=enabled)
    turn = h.call([user("q"), _tool_reply(replay), user("next")], assistant("done"), match_json_arguments=enabled)

    assert turn.matched == expected_matched
    # Stored node message is never rewritten or mutated in place.
    assert h.graph.nodes[1].message["tool_calls"][0]["function"]["arguments"] == original
    _assert_all_match_hashes_valid(h.graph)


def test_text_mode_json_argument_handles_deep_nesting_and_huge_ints_without_crashing() -> None:
    deep = '{"a":' * 1500 + "1" + "}" * 1500
    huge_int = '{"a": ' + "9" * 5000 + "}"

    for payload in (deep, huge_int):
        h = Harness()
        h.call([user("q")], _tool_reply(payload))
        exact = h.call([user("q"), _tool_reply(payload), user("next")], assistant("done"))
        assert exact.matched == 2
        diff = h.call([user("q"), _tool_reply(payload + " "), user("other")], assistant("done2"))
        assert diff.matched == 1
        _assert_all_match_hashes_valid(h.graph)


def test_text_mode_flat_tool_call_arguments_normalize_without_mutating_stored_message() -> None:
    h = Harness()
    original_msg = _tool_reply('{"x": 1, "y": 2}', flat=True)
    h.call([user("q")], original_msg)
    turn = h.call([user("q"), _tool_reply('{"x":1,"y":2}', flat=True), user("next")], assistant("done"))

    assert turn.matched == 2
    assert h.graph.nodes[1].message["tool_calls"][0]["arguments"] == '{"x": 1, "y": 2}'
    assert original_msg["tool_calls"][0]["arguments"] == '{"x": 1, "y": 2}'


def test_distinct_json_argument_samples_keep_distinct_model_nodes() -> None:
    """Two model samples differing in JSON whitespace remain two nodes with distinct delta hashes."""
    h = Harness()
    first = h.call([user("q")], _tool_reply('{"x": 1}'))
    second = h.call([user("q")], _tool_reply('{"x":1}'))

    assert first.output != second.output
    assert len(h.graph) == 3
    assert h.graph.nodes[first.output].match_hash != h.graph.nodes[second.output].match_hash
    assert h.graph.nodes[first.output].delta_hash != h.graph.nodes[second.output].delta_hash


def test_text_mode_fallback_uses_digest_not_python_equality_for_other_fields() -> None:
    """Python treats 1 == 1.0 == True, so non-argument metadata must be compared by canonical digest."""
    h = Harness()
    h.call([user("q")], _tool_reply('{"x": 1}', provider_specific_fields={"flag": 1}))
    turn_bool = h.call(
        [user("q"), _tool_reply('{"x":1}', provider_specific_fields={"flag": True}), user("u1")],
        assistant("a1"),
    )
    turn_float = h.call(
        [user("q"), _tool_reply('{"x":1}', provider_specific_fields={"flag": 1.0}), user("u2")],
        assistant("a2"),
    )

    assert turn_bool.matched == 1
    assert turn_float.matched == 1


@pytest.mark.parametrize(
    "stored, replayed, expected_matched",
    [
        # Single reasoning field aliased either direction.
        (assistant("ok", reasoning="think"), assistant("ok", reasoning_content="think"), 2),
        (assistant("ok", reasoning_content="think"), assistant("ok", reasoning="think"), 2),
        # Mirrored twin fields collapsed when client replays one.
        (
            assistant("ok", reasoning="think", reasoning_content="think"),
            assistant("ok", reasoning_content="think"),
            2,
        ),
        (
            assistant("ok", reasoning="think", reasoning_content="think"),
            assistant("ok", reasoning="think"),
            2,
        ),
        # Conflicting twin fields must NOT collapse.
        (
            assistant("ok", reasoning="A", reasoning_content="B"),
            assistant("ok", reasoning="A"),
            1,
        ),
        # Whitespace-only reasoning must NOT be silently dropped on replay.
        (assistant("ok", reasoning_content="\n"), assistant("ok"), 1),
        # Empty string reasoning vs omitted matches on fallback.
        (assistant("ok", reasoning=""), assistant("ok"), 2),
        # Empty content alongside tool calls matches absent content, unlike plain empty content.
        (_tool_reply('{"x": 1}', content=""), _tool_reply('{"x":1}'), 2),
    ],
)
def test_text_mode_reasoning_and_tool_empty_content_fallback(
    stored: dict, replayed: dict, expected_matched: int
) -> None:
    h = Harness()
    h.call([user("q")], stored)
    turn = h.call([user("q"), replayed, user("next")], assistant("done"))

    assert turn.matched == expected_matched
    _assert_all_match_hashes_valid(h.graph)


def test_stale_alias_does_not_continue_a_shadowed_model_sibling() -> None:
    """Adding a newer sibling with the same canonical hash invalidates aliases to the shadowed node."""
    h = Harness()
    first = h.call([user("q")], _tool_reply('{"x": 1}'), top_p=1.0)
    # Compact replay caches alias H_compact -> first.output (node 1).
    t1 = h.call([user("q"), _tool_reply('{"x":1}'), user("u1")], assistant("a1"))
    assert t1.matched == 2
    assert h.graph.nodes[t1.input_leaf].parent == first.output

    # Resample the original spaced spelling under different top_p -> node shadows first.output.
    second = h.call([user("q")], _tool_reply('{"x": 1}'), top_p=0.9)
    assert h.graph.shadowed_by(first.output) == second.output

    # A subsequent compact replay must follow the unshadowed newer sibling, never the shadowed node.
    t2 = h.call([user("q"), _tool_reply('{"x":1}'), user("u2")], assistant("a2"))
    assert t2.matched == 2
    assert h.graph.nodes[t2.input_leaf].parent == second.output
    _assert_all_match_hashes_valid(h.graph)


def test_stale_alias_invalidated_when_a_newer_equivalent_spelling_arrives() -> None:
    """A newer sibling with a third equivalent spelling wins over an older cached alias."""
    h = Harness()
    first = h.call([user("q")], _tool_reply('{"x": 1}'))
    t1 = h.call([user("q"), _tool_reply('{"x":1}'), user("u1")], assistant("a1"))
    assert h.graph.nodes[t1.input_leaf].parent == first.output

    # New sibling with a different canonical spelling that is also JSON-equivalent.
    second = h.call([user("q")], _tool_reply('{"x":  1}'))
    assert second.output != first.output

    t2 = h.call([user("q"), _tool_reply('{"x":1}'), user("u2")], assistant("a2"))
    assert t2.matched == 2
    assert h.graph.nodes[t2.input_leaf].parent == second.output


def test_exact_sibling_overrides_cached_alias_without_shadowing_original() -> None:
    h = Harness()
    first = h.call([user("q")], _tool_reply('{"x": 1}'))
    h.call([user("q"), _tool_reply('{"x":1}'), user("u1")], assistant("a1"))

    exact = h.call([user("q")], _tool_reply('{"x":1}'))
    t2 = h.call([user("q"), _tool_reply('{"x":1}'), user("u2")], assistant("a2"))

    assert h.graph.shadowed_by(first.output) is None
    assert h.graph.nodes[t2.input_leaf].parent == exact.output


def test_text_fallback_respects_tools_and_model_provenance() -> None:
    """Fallback must never alias a child created under a different tool set or model."""
    h = Harness()
    h.call([user("q")], _tool_reply('{"x": 1}'), tools=SEARCH, model="large")

    diff_tools = h.call([user("q"), _tool_reply('{"x":1}'), user("u1")], assistant("a1"), tools=EDIT, model="large")
    diff_model = h.call([user("q"), _tool_reply('{"x":1}'), user("u2")], assistant("a2"), tools=SEARCH, model="small")
    same_both = h.call([user("q"), _tool_reply('{"x":1}'), user("u3")], assistant("a3"), tools=SEARCH, model="large")

    assert diff_tools.matched == 0
    assert diff_model.matched == 0
    assert same_both.matched == 2


def test_text_fallback_walks_multiple_alias_depths_in_one_request() -> None:
    h = Harness()
    h.call([user("q")], _tool_reply('{"x": 1}'))
    h.call([user("q"), _tool_reply('{"x": 1}'), user("u1")], _tool_reply('{"y": 2}'))
    turn = h.call(
        [user("q"), _tool_reply('{"x":1}'), user("u1"), _tool_reply('{"y":2}'), user("u2")],
        assistant("done"),
    )

    assert turn.matched == 4
    assert len(h.graph.paths()) == 1
    _assert_all_match_hashes_valid(h.graph)
