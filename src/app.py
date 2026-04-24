"""Streamlit chat UI for DukeGPT."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from src.agent import DukeAgent


st.set_page_config(page_title="DukeGPT", page_icon="🔵", layout="wide")


@st.cache_resource
def get_agent():
    return DukeAgent()


def init_state():
    if "agent" not in st.session_state:
        st.session_state.agent = get_agent()
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar():
    with st.sidebar:
        st.header("DukeGPT")
        st.caption("A retrieval-augmented assistant for Duke students.")
        st.markdown(
            "**What it knows:** Duke-specific info scraped from public Duke sites "
            "(registrar, Trinity, Pratt, Student Affairs, library, OIT, DukeCard, "
            "CS department, advising, and more).\n\n"
            "**How it works:** hybrid dense+BM25 retrieval over a FAISS index, "
            "cross-encoder reranking, then answer synthesis with GPT 4.1 Mini via "
            "the OpenAI API. Toxic-bert + a hard-block regex guard the inputs."
        )
        if st.button("New conversation"):
            st.session_state.agent.reset()
            st.session_state.messages = []
            st.rerun()


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**[{s['n']}]** [{s['title']}]({s['url']})  \n*score: {s['score']:.3f}*")


def render_trace(trace):
    with st.expander("Trace (for debugging)"):
        st.json(trace)


def main():
    init_state()
    render_sidebar()

    st.title("DukeGPT")
    st.caption("Ask me anything about Duke: courses, dining, campus life, policies, and more.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])
            if m.get("trace"):
                render_trace(m["trace"])

    if prompt := st.chat_input("Ask a Duke question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                turn = st.session_state.agent.respond(prompt)
            st.markdown(turn.content)
            render_sources(turn.sources)
            render_trace(turn.trace)

        st.session_state.messages.append({
            "role": "assistant",
            "content": turn.content,
            "sources": turn.sources,
            "trace": turn.trace,
        })


if __name__ == "__main__":
    main()
