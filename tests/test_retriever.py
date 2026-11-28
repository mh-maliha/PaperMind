from rag.chatbot import ResearchChatbot, detect_intent
from rag.vector_store import BM25, bm25_tokens


def test_bm25_ranks_relevant_doc_first():
    docs = [bm25_tokens(t) for t in ["cats purr loudly", "the transformer model summarises papers",
                                     "network intrusion detection with cnn"]]
    scores = BM25(docs).scores(bm25_tokens("intrusion detection"))
    assert scores.argmax() == 2


def test_retrieval_returns_pages(svc):
    pid = svc.ids["cnn_ids"]
    hits = svc.retriever.retrieve("learning rate batch size optimizer", k=3, paper_ids=[pid])
    assert hits and hits[0].paper_id == pid
    assert "batch size of 256" in hits[0].text and hits[0].page == 1


def test_retrieval_respects_paper_filter(svc):
    pid = svc.ids["defect_prediction"]
    hits = svc.retriever.retrieve("intrusion detection accuracy", k=5, paper_ids=[pid])
    assert all(h.paper_id == pid for h in hits)


def test_intents():
    assert detect_intent("What are its limitations?") == "limitations"
    assert detect_intent("Which dataset was used?") == "dataset"
    assert detect_intent("How does it compare with paper B?") == "compare"
    assert detect_intent("What problem does this paper solve?") == "problem"


def test_chatbot_answers_with_citations(svc):
    bot = ResearchChatbot(svc)
    pid = svc.ids["cnn_ids"]
    a = bot.ask("What are its limitations?", [pid], use_llm=False)
    assert "NSL-KDD" in a.text and a.citations
    assert all(c.page for c in a.citations if c.status == "author-stated")
    assert "not stated by the authors" in a.text          # AI hypotheses are labelled
    a = bot.ask("Which dataset was used?", [svc.ids["rf_ids"]], use_llm=False)
    assert "UNSW-NB15" in a.text and a.citations[0].page == 1
    a = bot.ask("What learning rate was used?", [pid], use_llm=False)
    assert "0.001" in a.text


def test_chatbot_compare(svc):
    bot = ResearchChatbot(svc)
    a = bot.ask("How do they compare on datasets?", [svc.ids["cnn_ids"], svc.ids["rf_ids"]], use_llm=False)
    assert a.intent == "compare" and "NSL-KDD" in a.text and "UNSW-NB15" in a.text
