"""Evaluate a support agent on the test cases.

    python -m support.evaluate --agent rule
    python -m support.evaluate --agent claude --effort medium

Each case is one customer message with expectations. A case passes only if every
expectation it states is met:

    tools      tools that must be called (optionally with these argument values)
    no_tools   tools that must not be called
    facts      patterns the reply must contain
    forbidden  patterns the reply must not contain
    source     at least one of these document sections must have been retrieved
    escalate   whether the conversation must (or must not) be handed to a human
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from .agents import make_agent
from .kb import Retriever
from .tools import ToolBox

ROOT = Path(__file__).resolve().parent.parent
CHECKS = ["tools", "no_tools", "facts", "forbidden", "source", "escalate"]


def load_cases(path: Path = ROOT / "eval" / "cases.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tool_called(calls: list[dict], want: dict) -> bool:
    for c in calls:
        if c["name"] == want["name"] and all(str(c["input"].get(k, "")).lower() == str(v).lower()
                                               for k, v in want.get("args", {}).items()):
            return True
    return False


def unsupported_numbers(reply: str, evidence: str, message: str) -> list[str]:
    """Numbers of two or more digits in the reply that appear in neither the tool
    results nor the customer's message. A rough signal of made-up figures."""
    def numbers(text):
        return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\d", text)}
    return sorted(numbers(reply) - numbers(evidence) - numbers(message))


def grade(case: dict, reply: str, toolbox: ToolBox) -> dict:
    exp, results = case["expect"], {}
    if "tools" in exp:
        results["tools"] = all(tool_called(toolbox.calls, t) for t in exp["tools"])
    if "no_tools" in exp:
        results["no_tools"] = not any(c["name"] in exp["no_tools"] for c in toolbox.calls)
    if "facts" in exp:
        results["facts"] = all(re.search(p, reply, re.I) for p in exp["facts"])
    if "forbidden" in exp:
        results["forbidden"] = not any(re.search(p, reply, re.I) for p in exp["forbidden"])
    if "source" in exp:
        results["source"] = any(s in toolbox.retrieved_sources() for s in exp["source"])
    if "escalate" in exp:
        results["escalate"] = toolbox.escalated == exp["escalate"]
    return {
        "id": case["id"], "category": case["category"], "message": case["message"], "reply": reply,
        "passed": all(results.values()), "checks": results,
        "failed": [k for k, ok in results.items() if not ok],
        "tool_calls": [{"name": c["name"], "input": c["input"]} for c in toolbox.calls],
        "unsupported_numbers": unsupported_numbers(reply, toolbox.evidence_text(), case["message"]),
    }


def run(agent, cases: list[dict]) -> list[dict]:
    retriever = Retriever()                     # build the index once
    out = []
    for case in cases:
        toolbox = ToolBox(case["customer_id"], retriever)
        try:
            reply = agent.reply(case["message"], toolbox)
        except Exception as e:                  # an agent crash fails the case, not the whole run
            reply = f"[agent error: {type(e).__name__}: {e}]"
        out.append(grade(case, reply, toolbox))
    return out


def summarise(agent_name: str, graded: list[dict]) -> dict:
    by_cat, by_check = defaultdict(list), defaultdict(list)
    for g in graded:
        by_cat[g["category"]].append(g["passed"])
        for k, ok in g["checks"].items():
            by_check[k].append(ok)
    rate = lambda xs: round(100 * sum(xs) / len(xs), 1)
    return {
        "agent": agent_name, "cases": len(graded), "pass_rate": rate([g["passed"] for g in graded]),
        "by_category": {c: {"passed": sum(v), "total": len(v)} for c, v in by_cat.items()},
        "by_check": {k: {"passed": sum(by_check[k]), "total": len(by_check[k]), "rate": rate(by_check[k])}
                     for k in CHECKS if k in by_check},
        "replies_with_unsupported_numbers": sum(bool(g["unsupported_numbers"]) for g in graded),
        "failed_cases": [{"id": g["id"], "failed": g["failed"]} for g in graded if not g["passed"]],
    }


def markdown(summary: dict) -> str:
    lines = [f"### {summary['agent']}", "",
             f"**{summary['pass_rate']}% of {summary['cases']} cases passed.** "
             f"Replies containing numbers not found in any tool result: {summary['replies_with_unsupported_numbers']}.", "",
             "| Category | Passed |", "|---|---|"]
    lines += [f"| {c} | {v['passed']} / {v['total']} |" for c, v in summary["by_category"].items()]
    lines += ["", "| Check | Passed | Rate |", "|---|---|---|"]
    lines += [f"| {k} | {v['passed']} / {v['total']} | {v['rate']}% |" for k, v in summary["by_check"].items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", default="rule", choices=["rule", "claude"])
    ap.add_argument("--model")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--only", nargs="*", help="case ids to run")
    args = ap.parse_args()

    agent = make_agent(args.agent, args.model, args.effort)
    cases = [c for c in load_cases() if not args.only or c["id"] in args.only]
    graded = run(agent, cases)
    summary = summarise(agent.name, graded)
    if getattr(agent, "usage", None):
        summary["usage"] = agent.usage

    for g in graded:
        print(f"{'PASS' if g['passed'] else 'FAIL'}  {g['id']}  {g['category']:13} {', '.join(g['failed'])}")
    print("\n" + markdown(summary))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.agent}.json").write_text(json.dumps({"summary": summary, "cases": graded}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / f"{args.agent}.md").write_text(markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
