"""Streamlit UI for the course study assistant.  Run: streamlit run app.py"""

from pathlib import Path

import streamlit as st

import agent
import config
import prompts
import rag

st.set_page_config(page_title="LLM Course Study Assistant", page_icon="📚")
st.title("📚 LLM Course Study Assistant")
st.caption(f"Local model: {config.GEN_MODEL} | embeddings: {config.EMBED_MODEL}")

with st.sidebar:
    mode = st.radio("Mode", ["Plain RAG", "Agent (tools + reviewer)"])
    agent_mode = mode.startswith("Agent")
    use_rag = st.toggle("Use RAG (course notes)", value=True, disabled=agent_mode)
    top_k = st.slider("Chunks to retrieve (k)", 1, 8, config.TOP_K, disabled=agent_mode)
    if st.button("Show system prompt (4T's)"):
        if agent_mode:
            st.code(prompts.AGENT_SYSTEM_PROMPT + prompts.AGENT_CAR_ADDENDUM)
            st.code(prompts.REVIEWER_SYSTEM_PROMPT)
        else:
            st.code(prompts.SYSTEM_PROMPT if use_rag else prompts.SYSTEM_PROMPT_NO_RAG)


@st.cache_resource
def load_index() -> rag.Index | None:
    if not Path(config.INDEX_PATH).exists():
        return None
    return rag.Index(config.INDEX_PATH)


@st.cache_resource
def load_car_index() -> rag.Index | None:
    return agent.load_car_index()


index = load_index()
if (use_rag or agent_mode) and index is None:
    st.error("No index found. Run `python build_index.py` first.")
    st.stop()

question = st.text_input("Ask a question about the course:")

if question and agent_mode:
    car_index = load_car_index()
    if car_index is None:
        st.info("Car tool is off. Run `python experiment_llm.py --build` to enable estimate_mpg.")
    with st.spinner("Agent working locally (searching, answering, fact-checking)..."):
        try:
            result = agent.run_agent(question, index, car_index)
        except Exception as exc:  # Ollama not running, model lacks tool support, etc.
            st.error(f"Agent failed: {exc}")
            st.stop()

    st.subheader("Answer")
    st.write(result["answer"])
    st.caption(f"Reviewer verdict: {result['review']}")

    with st.expander("Agent trace (what the agent did)", expanded=True):
        for line in result["trace"]:
            st.write("- " + line)
    st.subheader("Retrieved chunks")
    for c in result["chunks"]:
        with st.expander(f"{c['source']} (chunk {c['chunk_id']}) - similarity {c['score']:.3f}"):
            st.write(c["text"])

elif question:
    chunks = index.retrieve(question, top_k) if use_rag else None
    system = prompts.SYSTEM_PROMPT if use_rag else prompts.SYSTEM_PROMPT_NO_RAG
    user = prompts.build_user_prompt(question, chunks)

    with st.spinner("Thinking locally..."):
        try:
            answer = rag.chat(system, user, config.TEMPERATURE)
        except Exception as exc:  # Ollama not running, model missing, etc.
            st.error(f"Could not reach the local model: {exc}")
            st.stop()

    st.subheader("Answer")
    st.write(answer)

    if chunks:
        st.subheader("Retrieved chunks")
        for c in chunks:
            with st.expander(f"{c['source']} (chunk {c['chunk_id']}) - similarity {c['score']:.3f}"):
                st.write(c["text"])
    else:
        st.info("RAG is off: this answer came from the model's own knowledge only.")
