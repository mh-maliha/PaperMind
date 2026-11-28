"""Research Assistant: chat with your papers; every answer cites pages."""
import streamlit as st

from rag.chatbot import ResearchChatbot
from utils.ui import card, empty_state, page_header, pick_papers, render_sources, services

svc = services()
page_header("Research Assistant", "Ask questions about your papers. Answers come only from the selected papers and "
            "cite the page of every supporting passage. "
            + ("An LLM writes the answer from retrieved passages and each statement is checked against the paper."
               if svc.llm.enabled else "LLM is off: answers are assembled from the most relevant sentences."),
            eyebrow="Research")

AVATARS = {"user": ":material/person:", "assistant": ":material/psychology:"}

with card():
    ids = pick_papers(svc, "Ask about these papers", key="chat_pick", default_all=False)
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    use_llm = c1.toggle("Use LLM", value=svc.llm.enabled, disabled=not svc.llm.enabled)
    if c2.button("Clear chat", width="stretch", icon=":material/delete_sweep:"):
        st.session_state["chat_history"] = []
        st.rerun()

if not ids:
    if svc.repo.count_papers():
        empty_state("Select papers to start", "Choose one or more papers above, then ask a question or pick a "
                    "suggestion.", icon="chat")
    st.stop()

bot = ResearchChatbot(svc)
hist_key = "chat_history"
st.session_state.setdefault(hist_key, [])

suggestions = ["What problem does this paper solve?", "What are its limitations?", "Which dataset was used?",
               "What methodology is used?", "What are the key results?"]
if len(ids) >= 2:
    suggestions.append("How do these papers compare on datasets?")
clicked = None
if not st.session_state[hist_key]:
    st.caption("Try asking")
with st.container(horizontal=True, gap="small"):
    for i, s in enumerate(suggestions):
        if st.button(s, key=f"sugg_{i}", type="secondary", width="content"):
            clicked = s

for m in st.session_state[hist_key]:
    with st.chat_message(m["role"], avatar=AVATARS.get(m["role"])):
        st.markdown(m["content"])
        if m.get("citations"):
            with st.expander(f"{len(m['citations'])} source(s)", icon=":material/attach_file:"):
                render_sources(m["citations"])

question = st.chat_input("Ask a question about the selected papers…") or clicked
if question:
    st.session_state[hist_key].append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Searching the papers…"):
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state[hist_key][:-1]]
            ans = bot.ask(question, ids, history=history, use_llm=use_llm)
        st.markdown(ans.text)
        if ans.citations:
            with st.expander(f"{len(ans.citations)} source(s)", expanded=True, icon=":material/attach_file:"):
                render_sources(ans.citations)
        st.caption(f"intent: {ans.intent} · mode: {ans.mode}")
    st.session_state[hist_key].append({"role": "assistant", "content": ans.text, "citations": ans.citations})
