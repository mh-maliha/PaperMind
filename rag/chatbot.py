"""Intelligent Research Chatbot (module 06).

Answers questions about one or more papers with page-referenced citations.

Routing:
  1. Detect the intent (problem, limitations, dataset, method, results,
     contributions, future work, comparison, summary, general).
  2. For structured intents, answer from the stored evidence-based analysis
     (fast, precise, every line has a page).
  3. Always retrieve supporting passages (hybrid BM25 + vector search).
  4. If an LLM is configured, it writes the answer from those passages only;
     its claims are then verified against the paper. Otherwise PaperMind
     composes an extractive answer from the best-matching sentences.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.schemas import Evidence, Status
from core.text_cleaner import truncate

INTENTS: dict[str, str] = {
    "compare": r"\b(compare|comparison|differ|difference|versus|vs\.?|better than|similar(ities)?|contrast)\b",
    "limitations": r"\b(limitations?|weakness(es)?|drawbacks?|shortcomings?|caveats?|threats? to validity|flaws?)\b",
    "future": r"\b(future (work|research|directions?)|next steps?|open (problems|questions)|research gaps?|gaps?)\b",
    "dataset": r"\b(datasets?|data ?sets?|corpus|corpora|benchmarks?|which data|what data)\b",
    "results": r"\b(results?|accuracy|performance|metrics?|score|f1|auc|rouge|how well|outperform|findings?)\b",
    "method": r"\b(method(ology)?|approach|model|algorithm|architecture|how (does|do|did) (it|they|the)|technique)\b",
    "problem": r"\b(problem|motivation|why|objective|goal|aim|research questions?|address|solve)\b",
    "contributions": r"\b(contributions?|novelty|novel|new in|what('s| is) new)\b",
    "summary": r"\b(summar(y|ise|ize)|tl;?dr|overview|what is (this|the) paper about|main idea)\b",
}
_INTENT_RE = {k: re.compile(v, re.I) for k, v in INTENTS.items()}


@dataclass
class Answer:
    text: str
    citations: list[Evidence] = field(default_factory=list)
    intent: str = "general"
    mode: str = "extractive"          # extractive | llm
    passages: list = field(default_factory=list)


def detect_intent(q: str) -> str:
    for name, rx in _INTENT_RE.items():   # ordered by priority
        if rx.search(q):
            return name
    return "general"


def _structured_evidence(intent: str, bundle) -> tuple[str, list[Evidence]]:
    ins, lim, summ = bundle.insights, bundle.limitations, bundle.summary
    if intent == "limitations":
        return "Limitations stated by the authors", lim.stated[:5]
    if intent == "future":
        return "Future directions stated by the authors", lim.future_directions[:4]
    if intent == "dataset":
        return "Datasets used", [d.evidence for d in ins.used_datasets[:4]]
    if intent == "results":
        return "Key results", (summ.structured.get("Experimental results") or ins.findings)[:4]
    if intent == "method":
        return "Methodology", (summ.structured.get("Methodology") or ins.proposed_solutions)[:4]
    if intent == "problem":
        ev = (summ.structured.get("Problem statement", []) + summ.structured.get("Research objectives", []))
        return "Problem and objectives", ev[:4]
    if intent == "contributions":
        return "Contributions", ins.contributions[:4]
    if intent == "summary":
        ev = ([summ.tldr] if summ.tldr else []) + summ.overview[:4]
        return "Summary", ev
    return "", []


class ResearchChatbot:
    def __init__(self, services):
        self.svc = services
        self.retriever = services.retriever

    def ask(self, question: str, paper_ids: list[int], history: list[dict] | None = None,
            use_llm: bool = True) -> Answer:
        from ai_engine.pipeline import load_bundles

        question = question.strip()
        if not question:
            return Answer("Please ask a question.")
        if not paper_ids:
            return Answer("Select at least one paper to ask about.")
        intent = detect_intent(question)
        bundles = load_bundles(self.svc.repo, paper_ids)
        k = max(self.svc.settings.retrieval_k, 3 * len(paper_ids) if intent == "compare" else 0)
        passages = self.retriever.retrieve(question, k=k, paper_ids=paper_ids,
                                           per_paper_min=2 if len(paper_ids) > 1 else 0)

        # Gather structured evidence per paper
        structured: list[tuple[object, str, list[Evidence]]] = []
        if intent not in ("general", "compare"):
            for b in bundles:
                heading, evs = _structured_evidence(intent, b)
                for e in evs:
                    e.paper_id, e.paper_title = b.id, b.title
                structured.append((b, heading, evs))

        if use_llm and self.svc.llm.enabled:
            try:
                return self._llm_answer(question, intent, bundles, passages, structured, history)
            except Exception as exc:   # fall back gracefully
                ans = self._extractive_answer(question, intent, bundles, passages, structured)
                ans.text = f"_LLM unavailable ({truncate(str(exc), 120)}); showing an extractive answer._\n\n" + ans.text
                return ans
        return self._extractive_answer(question, intent, bundles, passages, structured)

    # ------------------------------------------------------------------
    def _extractive_answer(self, question, intent, bundles, passages, structured) -> Answer:
        cites: list[Evidence] = []
        lines: list[str] = []

        def cite(e: Evidence) -> str:
            cites.append(e)
            return f"[{len(cites)}]"

        if intent == "compare" and len(bundles) >= 2:
            from ai_engine.comparison_engine import compare
            table = compare(bundles)
            aspect = "Algorithms"
            for dim, rx in {"Datasets": "data", "Limitations": "limit|weak", "Performance metrics": "result|perform|accura|metric",
                            "Research objectives": "goal|objective|problem|aim", "Contributions": "contribut|novel"}.items():
                if re.search(rx, question, re.I):
                    aspect = dim
                    break
            lines.append(f"**Comparison — {aspect}**\n")
            for b in bundles:
                cell = table[aspect].get(b.id)
                ref = " ".join(cite(e) for e in (cell.evidence[:2] if cell else []))
                lines.append(f"- **{b.short_title}**: {cell.text.replace(chr(10), ' ') if cell else '—'} {ref}")
            lines.append("\n_Open the Paper Comparison page for all dimensions side by side._")
        elif structured and any(evs for _, _, evs in structured):
            for b, heading, evs in structured:
                if len(bundles) > 1:
                    lines.append(f"**{b.short_title} — {heading}**")
                else:
                    lines.append(f"**{heading}**")
                if not evs:
                    lines.append("- Nothing explicit was found in this paper.")
                for e in evs:
                    tag = " _(AI hypothesis)_" if e.status == Status.HEURISTIC else ""
                    lines.append(f"- {e.text}{tag} {cite(e)}")
                lines.append("")
            if intent == "limitations":
                hyp = [e for b in bundles for e in b.limitations.methodological_weaknesses[:2]]
                if hyp:
                    lines.append("**Additional reviewer hypotheses (not stated by the authors)**")
                    for e in hyp:
                        lines.append(f"- {e.text}" + (f" {cite(e)}" if e.page else ""))
        else:
            best = self.retriever.best_sentences(question, passages, n=4)
            if not best:
                return Answer("I couldn't find anything in the selected paper(s) that answers this. "
                              "Try rephrasing, or check that the right papers are selected.", [], intent, "extractive", passages)
            lines.append("Here are the most relevant passages:\n")
            for e in best:
                prefix = f"**{e.paper_title[:40]}**: " if len(bundles) > 1 else ""
                lines.append(f"- {prefix}{e.text} {cite(e)}")
        return Answer("\n".join(lines).strip(), cites, intent, "extractive", passages)

    # ------------------------------------------------------------------
    def _llm_answer(self, question, intent, bundles, passages, structured, history) -> Answer:
        from ai_engine.llm_client import SYSTEM, complete
        from ai_engine.verification import verify_claims
        from ai_engine.pipeline import stored_sentences

        sources: list[Evidence] = []
        blocks = []
        for b, heading, evs in structured:
            for e in evs[:4]:
                sources.append(e)
                blocks.append(f"[{len(sources)}] ({e.paper_title}, p.{e.page}, {heading}) {e.text}")
        for p in passages:
            e = Evidence(p.text, p.page, p.section, "Retrieved passage", round(p.score, 3), Status.EXTRACTED,
                         paper_id=p.paper_id, paper_title=p.paper_title)
            sources.append(e)
            blocks.append(f"[{len(sources)}] ({p.paper_title}, p.{p.page}, {p.section}) {truncate(p.text, 1200)}")
        hist = ""
        if history:
            hist = "Conversation so far:\n" + "\n".join(f"{m['role']}: {truncate(m['content'], 300)}" for m in history[-4:]) + "\n\n"
        prompt = (f"{hist}Sources:\n" + "\n\n".join(blocks) +
                  f"\n\nQuestion: {question}\n\nAnswer using only the sources. Cite every claim with its source "
                  "number like [2]. If the sources do not contain the answer, say so. When discussing limitations, "
                  "distinguish what the authors state from your own inference.")
        text = complete(self.svc.llm, SYSTEM, prompt)
        used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(sources)})
        # renumber to only the cited sources
        mapping = {old: new + 1 for new, old in enumerate(used)}
        text = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping[int(m.group(1))]}]" if int(m.group(1)) in mapping else "", text)
        cites = [sources[i - 1] for i in used]
        # verification against the papers' sentences
        sents = [s for b in bundles for s in stored_sentences(self.svc.repo, b.id)]
        checks = verify_claims(re.sub(r"\[\d+\]", "", text), sents, " ".join(s.text for s in sents), "Answer")
        n_unver = sum(1 for c in checks if c.status == Status.UNVERIFIED)
        if checks and n_unver:
            text += f"\n\n_⚠️ {n_unver} of {len(checks)} statements could not be matched to the paper text — check the cited pages._"
        return Answer(text, cites, intent, "llm", passages)
