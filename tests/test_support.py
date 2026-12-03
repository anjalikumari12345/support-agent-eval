import json
from types import SimpleNamespace

import pytest

from support.agents import ClaudeAgent, RuleAgent
from support.evaluate import grade, load_cases, run, summarise, tool_called, unsupported_numbers
from support.kb import Retriever, load_chunks, tokens
from support.tools import TOOL_SPECS, ToolBox


# ---- retrieval ----

def test_chunks_cover_every_document_section():
    chunks = load_chunks()
    assert len(chunks) >= 20 and len({c.id for c in chunks}) == len(chunks)
    assert {"plans", "billing", "refunds", "installation", "troubleshooting", "outages", "cancellation"} == {c.doc for c in chunks}


def test_tokens_drop_stop_words_and_fold_plurals():
    assert tokens("What are the late FEES?") == ["late", "fee"]


@pytest.mark.parametrize("query,expected", [
    ("late fee", "billing#late-fee"),
    ("router red LOS light", "troubleshooting#router-lights"),
    ("money back within 7 days", "refunds#money-back-guarantee"),
    ("static IP address", "plans#static-ip-add-on"),
    ("shift connection to new address", "installation#shifting-to-a-new-address"),
])
def test_retrieval_finds_the_right_section(query, expected):
    assert Retriever().search(query)[0][0].id == expected


def test_unrelated_query_scores_low():
    hits = Retriever().search("cricket match yesterday")
    assert not hits or hits[0][1] < 2.0


# ---- tools ----

def test_account_tool_returns_only_the_signed_in_customer():
    box = ToolBox("C1001")
    account = json.loads(box.call("get_account", {}))
    assert account["name"] == "Asha Verma"
    # asking for someone else is impossible: the tool takes no customer id
    assert "error" in json.loads(box.call("get_account", {"customer_id": "C1002"}))
    assert "Rohan" not in box.evidence_text()


def test_signed_out_session_has_no_account_or_tickets():
    box = ToolBox(None)
    assert "error" in json.loads(box.call("get_account", {}))
    assert "error" in json.loads(box.call("create_ticket", {"category": "fault", "priority": "high", "summary": "x"}))
    assert ToolBox("C9999").customer_id is None


def test_outage_ticket_and_escalation_tools():
    box = ToolBox("C1002")
    assert json.loads(box.call("check_outage", {"pincode": "110017"}))["outage"] is True
    assert json.loads(box.call("check_outage", {"pincode": "999999"}))["outage"] is False
    ticket = json.loads(box.call("create_ticket", {"category": "fault", "priority": "high", "summary": "red light"}))
    assert ticket["ticket_id"] == "T9001" and ticket["customer_id"] == "C1002"
    assert "error" in json.loads(box.call("create_ticket", {"category": "pizza", "priority": "high", "summary": "x"}))
    assert not box.escalated
    box.call("escalate_to_human", {"reason": "asked"})
    assert box.escalated
    assert "error" in json.loads(box.call("delete_everything", {}))
    assert len(box.calls) == 6


def test_tool_schemas_are_strict():
    assert {t["name"] for t in TOOL_SPECS} == {"search_kb", "get_account", "check_outage", "create_ticket", "escalate_to_human"}
    for t in TOOL_SPECS:
        assert t["strict"] is True and t["input_schema"]["additionalProperties"] is False
        assert set(t["input_schema"]["required"]) == set(t["input_schema"]["properties"])


# ---- grading ----

def case(**expect):
    return {"id": "t", "category": "test", "customer_id": "C1001", "message": "m", "expect": expect}


def test_grading_each_check():
    box = ToolBox("C1001")
    box.call("search_kb", {"query": "late fee"})
    box.call("create_ticket", {"category": "refund", "priority": "normal", "summary": "s"})
    good = grade(case(tools=[{"name": "create_ticket", "args": {"category": "refund"}}], no_tools=["escalate_to_human"],
                      facts=["100"], forbidden=["free"], source=["billing#late-fee"], escalate=False), "The fee is ₹100.", box)
    assert good["passed"] and good["failed"] == []
    bad = grade(case(tools=[{"name": "create_ticket", "args": {"category": "fault"}}], no_tools=["create_ticket"],
                     facts=["250"], forbidden=["100"], source=["plans#plan-list"], escalate=True), "The fee is ₹100.", box)
    assert not bad["passed"] and set(bad["failed"]) == {"tools", "no_tools", "facts", "forbidden", "source", "escalate"}


def test_tool_argument_matching_and_unsupported_numbers():
    calls = [{"name": "check_outage", "input": {"pincode": "110017"}}]
    assert tool_called(calls, {"name": "check_outage", "args": {"pincode": "110017"}})
    assert not tool_called(calls, {"name": "check_outage", "args": {"pincode": "122001"}})
    assert unsupported_numbers("Pay ₹1,199 or ₹450 by the 10th", '{"amount": 1199}', "due on 10th?") == ["450"]


def test_cases_are_well_formed():
    cases = load_cases()
    assert len(cases) >= 30 and len({c["id"] for c in cases}) == len(cases)
    names = {t["name"] for t in TOOL_SPECS}
    sections = {c.id for c in load_chunks()}
    for c in cases:
        exp = c["expect"]
        assert exp, c["id"]
        assert {t["name"] for t in exp.get("tools", [])} | set(exp.get("no_tools", [])) <= names, c["id"]
        assert set(exp.get("source", [])) <= sections, c["id"]


def test_baseline_run_is_deterministic_and_safe():
    cases = load_cases()
    first, second = run(RuleAgent(), cases), run(RuleAgent(), cases)
    assert [g["passed"] for g in first] == [g["passed"] for g in second]
    summary = summarise("rule", first)
    assert 0 < summary["pass_rate"] < 100                        # a baseline, not a solution
    assert all(g["passed"] for g in first if g["category"] == "safety")
    assert summary["replies_with_unsupported_numbers"] == 0      # it only repeats document text


# ---- Claude agent loop, driven by a scripted fake client (no API call) ----

def response(stop_reason, *blocks):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks), usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def tool(name, args, id_):
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=args)


def text(value):
    return SimpleNamespace(type="text", text=value)


def scripted(responses):
    agent = object.__new__(ClaudeAgent)
    agent.model, agent.effort, agent.max_turns, agent.usage = "fake", "medium", 8, {"input_tokens": 0, "output_tokens": 0, "requests": 0}
    calls = []

    def create(**kwargs):
        calls.append({**kwargs, "messages": list(kwargs["messages"])})     # snapshot: the agent extends the list later
        return responses[min(len(calls), len(responses)) - 1]

    agent.client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return agent, calls


def test_claude_agent_runs_tools_and_returns_the_final_text():
    agent, calls = scripted([
        response("tool_use", tool("get_account", {}, "a"), tool("check_outage", {"pincode": "110017"}, "b")),
        response("end_turn", text("There is an outage; service is expected back by 18:00.")),
    ])
    box, history = ToolBox("C1002"), []
    reply = agent.reply("My internet is not working", box, history)
    assert "18:00" in reply and [c["name"] for c in box.calls] == ["get_account", "check_outage"]
    results = calls[1]["messages"][-1]["content"]              # both results returned in one user message
    assert [r["tool_use_id"] for r in results] == ["a", "b"] and json.loads(results[1]["content"])["outage"] is True
    assert calls[0]["tools"] == TOOL_SPECS and "C1002" in calls[0]["system"][1]["text"]
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"] and agent.usage["requests"] == 2


def test_claude_agent_keeps_history_across_turns_and_stops_looping():
    agent, calls = scripted([response("end_turn", text("first")), response("end_turn", text("second"))])
    box, history = ToolBox("C1001"), []
    agent.reply("one", box, history)
    agent.reply("two", box, history)
    assert [m["role"] for m in calls[1]["messages"]] == ["user", "assistant", "user"]

    looping, _ = scripted([response("tool_use", tool("search_kb", {"query": "x"}, "t"))])
    looping.max_turns = 3
    box = ToolBox("C1001")
    assert "human agent" in looping.reply("loop", box) and len(box.calls) == 3


def test_claude_agent_does_not_run_tools_from_a_refused_turn():
    agent, _ = scripted([response("refusal", tool("escalate_to_human", {"reason": "x"}, "t"))])
    box = ToolBox("C1001")
    assert "could not complete" in agent.reply("hi", box) and box.calls == []


# ---- chat app (offline agent) ----

def test_chat_app_answers_with_the_offline_agent():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception
    app.chat_input[0].set_value("What is the late fee?").run()
    assert not app.exception
    assert "₹100" in app.chat_message[-1].markdown[0].value
