"""Chat with the support agent. Run:  streamlit run app.py"""
import json
import os

import streamlit as st

from support.agents import ClaudeAgent, RuleAgent
from support.kb import Retriever
from support.tools import DATA, ToolBox

st.set_page_config(page_title="Nimbus Fibre support agent", page_icon="💬")
CUSTOMERS = json.loads(DATA.read_text(encoding="utf-8"))["customers"]


@st.cache_resource
def retriever() -> Retriever:
    return Retriever()


def reset() -> None:
    st.session_state.chat = []           # what is shown: role, text, tool calls
    st.session_state.history = []        # API messages for the Claude agent
    st.session_state.toolbox = ToolBox(st.session_state.get("customer"), retriever())


with st.sidebar:
    st.header("Session")
    st.selectbox("Signed-in customer", [None, *CUSTOMERS], key="customer", on_change=reset,
                 format_func=lambda c: "Not signed in" if c is None else f"{c}: {CUSTOMERS[c]['name']} ({CUSTOMERS[c]['plan']})")
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    st.radio("Agent", ["Rule-based baseline (offline)", "Claude"], key="agent_kind", on_change=reset)
    if st.session_state.agent_kind == "Claude" and not has_key:
        st.warning("Set ANTHROPIC_API_KEY and install the `anthropic` package to use the Claude agent.")
    st.button("New conversation", on_click=reset)
    st.caption("Nimbus Fibre is a fictional company. All customers and data are made up.")

if "toolbox" not in st.session_state:
    reset()

st.title("Nimbus Fibre support")
st.caption("Try: “My internet is not working” (as C1002), “What is the late fee?”, “I want to cancel”.")


def show(turn: dict) -> None:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])
        if turn.get("calls"):
            with st.expander(f"Tools used ({len(turn['calls'])})"):
                for c in turn["calls"]:
                    st.markdown(f"**{c['name']}** `{json.dumps(c['input'], ensure_ascii=False)}`")
                    st.json(c["output"], expanded=False)


for turn in st.session_state.chat:
    show(turn)

if message := st.chat_input("Type your message"):
    user = {"role": "user", "text": message}
    st.session_state.chat.append(user)
    show(user)
    toolbox = st.session_state.toolbox
    before = len(toolbox.calls)
    try:
        if st.session_state.agent_kind == "Claude":
            text = ClaudeAgent().reply(message, toolbox, st.session_state.history)
        else:
            text = RuleAgent().reply(message, toolbox)
    except Exception as e:
        text = f"The agent could not answer: {type(e).__name__}: {e}"
    reply = {"role": "assistant", "text": text, "calls": toolbox.calls[before:]}
    st.session_state.chat.append(reply)
    show(reply)
    if toolbox.escalated:
        st.info("This conversation has been handed to a human agent.")
