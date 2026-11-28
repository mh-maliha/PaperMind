"""Chat with your papers; every answer cites pages."""
import streamlit as st

from rag.chatbot import ResearchChatbot
from utils.ui import pick_papers, services

svc = services()
st.title("💬 Research Chat")
st.caption("Answers come only from the selected papers and cite the page of every supporting passage. "
           + ("An LLM writes the answer from retrieved passages and each statement is checked against the paper."
              if svc.llm.enabled else "LLM is off: answers are assembled from the most relevant sentences."))

ids = pick_papers(svc, "Ask about these papers", key="chat_pick", default_all=False)
if not ids:
    st.info("Select one or more papers to start.")
    st.stop()

bot = ResearchChatbot(svc)
hist_key = "chat_history"
st.session_state.setdefault(hist_key, [])

c1, c2 = st.columns([4, 1])
use_llm = c1.toggle("Use LLM", value=svc.llm.enabled, disabled=not svc.llm.enabled)
if c2.button("Clear chat", width="stretch"):
    st.session_state[hist_key] = []
    st.rerun()

suggestions = ["What problem does this paper solve?", "What are its limitations?", "Which dataset was used?",
               "What methodology is used?", "What are the key results?"]
if len(ids) >= 2:
    suggestions.append("How do these papers compare on datasets?")
cols = st.columns(len(suggestions))
clicked = None
for col, s in zip(cols, suggestions):
    if col.button(s, width="stretch"):
        clicked = s

for i, m in enumerate(st.session_state[hist_key]):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("citations"):
            with st.expander(f"📎 {len(m['citations'])} source(s)"):
                for n, e in enumerate(m["citations"], 1):
                    st.markdown(f"**[{n}]** {e.paper_title} — p. {e.page or '?'} · {e.section.replace('_', ' ')}")
                    st.caption(e.text[:700])

question = st.chat_input("Ask a question about the selected papers…") or clicked
if question:
    st.session_state[hist_key].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the papers…"):
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state[hist_key][:-1]]
            ans = bot.ask(question, ids, history=history, use_llm=use_llm)
        st.markdown(ans.text)
        if ans.citations:
            with st.expander(f"📎 {len(ans.citations)} source(s)", expanded=True):
                for n, e in enumerate(ans.citations, 1):
                    st.markdown(f"**[{n}]** {e.paper_title} — p. {e.page or '?'} · {e.section.replace('_', ' ')}")
                    st.caption(e.text[:700])
        st.caption(f"intent: {ans.intent} · mode: {ans.mode}")
    st.session_state[hist_key].append({"role": "assistant", "content": ans.text, "citations": ans.citations})
