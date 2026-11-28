"""Generate synthetic research-paper PDFs for tests and demos.

These papers are fictional: authors, numbers and findings are invented so the
pipeline can be exercised end to end without copyrighted PDFs.

    python -m tests.sample_papers  # writes PDFs to data/samples/
"""
from __future__ import annotations

import io
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, FrameBreak

PAPERS: list[dict] = [
    {
        "slug": "cnn_ids",
        "title": "Deep Convolutional Networks for Network Intrusion Detection",
        "authors": "Amina Rahman, David Chen and Laura Fischer",
        "affil": "Department of Computer Science, Northbridge University",
        "venue": "Proceedings of the 2023 IEEE Conference on Network Security",
        "two_column": True,
        "keywords": "intrusion detection; convolutional neural network; network security; deep learning",
        "abstract": (
            "Network intrusion detection systems must recognise novel attacks in high-volume traffic. "
            "Traditional signature-based systems fail to detect zero-day attacks. "
            "In this paper, we propose a deep convolutional neural network (CNN) that converts flow features into two-dimensional "
            "representations for intrusion detection. We evaluate the model on the NSL-KDD dataset and achieve 98.7% accuracy "
            "and an F1-score of 0.97, outperforming Random Forest and SVM baselines. Our results show that "
            "convolutional feature learning reduces false alarms by 23% compared with classical classifiers."
        ),
        "sections": [
            ("1. Introduction", [
                "Cyberattacks on enterprise networks continue to grow in volume and sophistication. "
                "Intrusion detection systems (IDS) are a key defence, yet signature-based systems cannot recognise previously unseen attacks. "
                "Machine learning approaches have been proposed, but existing methods rely on hand-crafted features and suffer from high false alarm rates.",
                "The goal of this study is to investigate whether convolutional feature learning can improve detection of rare attack classes. "
                "We ask the following research question: can a CNN trained on flow features outperform classical classifiers on imbalanced intrusion data? "
                "Our main contributions are as follows. We propose a feature-to-image transformation for network flows. "
                "We design a lightweight CNN architecture for intrusion detection. We present an extensive evaluation against Random Forest, SVM and XGBoost baselines.",
            ]),
            ("2. Related Work", [
                "Early IDS research used decision trees and support vector machines. Previous approaches based on SVM struggle with high-dimensional traffic data. "
                "Deep learning methods such as LSTM and autoencoders have been applied to sequence-based detection (Kim et al., 2019).",
            ]),
            ("3. Methodology", [
                "We use the NSL-KDD dataset, which contains 125,973 training records and 22,544 test records with 41 features. "
                "Each record is normalised and reshaped into an 8x8 grid. Our model consists of three convolutional layers followed by two fully connected layers. "
                "The network is trained with the Adam optimizer, a learning rate of 0.001 and a batch size of 256 for 50 epochs. "
                "We apply SMOTE oversampling to address class imbalance in the minority attack categories.",
            ]),
            ("4. Experimental Results", [
                "The proposed CNN achieves an accuracy of 98.7% and a macro F1-score of 0.97 on the NSL-KDD test set. "
                "Random Forest reaches 95.2% accuracy and SVM reaches 92.4% accuracy. "
                "Our model reduces the false positive rate from 4.1% to 3.2%, a 23% relative improvement. "
                "Detection recall for the rare U2R class improves from 0.41 to 0.68. "
                "Table 2 reports precision and recall for each attack class, and Figure 3 shows the confusion matrix.",
            ]),
            ("5. Limitations", [
                "This study has several limitations. First, our evaluation is limited to the NSL-KDD dataset, which is outdated and may not reflect modern traffic. "
                "The model may not generalize to encrypted traffic or to other network environments. "
                "Second, we did not evaluate inference latency on real-time high-throughput links. "
                "Finally, the dataset is highly imbalanced and the rare classes contain very few samples.",
            ]),
            ("6. Conclusion", [
                "In this paper we presented a CNN-based intrusion detection model that outperforms classical baselines on NSL-KDD. "
                "Future work will evaluate the approach on CICIDS2017 and UNSW-NB15 and explore adversarial robustness.",
            ]),
            ("References", [
                "[1] M. Tavallaee, E. Bagheri, W. Lu, and A. Ghorbani. A detailed analysis of the KDD CUP 99 data set. 2009.",
                "[2] J. Kim, N. Shin, S. Jo, and S. Kim. Method of intrusion detection using deep neural network. 2017.",
                "[3] N. Moustafa and J. Slay. UNSW-NB15: a comprehensive data set for network intrusion detection. 2015.",
            ]),
        ],
    },
    {
        "slug": "rf_ids",
        "title": "Ensemble Learning for Intrusion Detection on Imbalanced Traffic",
        "authors": "Kenji Watanabe and Priya Nair",
        "affil": "School of Engineering, Eastlake Institute of Technology",
        "venue": "Journal of Information Security, 2022",
        "two_column": False,
        "keywords": "intrusion detection; random forest; class imbalance; ensemble learning",
        "abstract": (
            "Class imbalance is a persistent challenge for machine-learning intrusion detection. "
            "We present an ensemble framework combining Random Forest and XGBoost with cost-sensitive learning. "
            "Experiments on the UNSW-NB15 dataset show 94.1% accuracy and a recall of 0.91 for minority attack classes. "
            "The results indicate that cost-sensitive ensembles improve minority-class detection without deep learning."
        ),
        "sections": [
            ("1. Introduction", [
                "Machine-learning intrusion detection suffers from extreme class imbalance, where rare attacks are underrepresented. "
                "The objective of this work is to improve minority-class detection with interpretable models. "
                "In this paper, we propose a cost-sensitive ensemble of Random Forest and XGBoost classifiers. "
                "We also provide a feature-importance analysis that explains which traffic features drive detection.",
            ]),
            ("2. Methodology", [
                "We use the UNSW-NB15 dataset with 2,540,044 records and nine attack families. "
                "We train a Random Forest with 300 trees and an XGBoost model with a maximum depth of 8, and combine them with soft voting. "
                "Class weights are set inversely proportional to class frequency. We conduct 5-fold cross-validation and report mean and standard deviation.",
            ]),
            ("3. Results", [
                "The ensemble achieves 94.1% accuracy (std 0.3) and a macro F1-score of 0.89 on UNSW-NB15. "
                "Minority-class recall improves from 0.72 to 0.91 compared with an unweighted Random Forest. "
                "XGBoost alone reaches 92.8% accuracy. Feature importance shows that connection duration and source bytes are the strongest predictors.",
            ]),
            ("4. Discussion", [
                "A limitation of our approach is its dependence on a single benchmark dataset. "
                "The selected features are specific to UNSW-NB15 and the model may not transfer to other datasets without retraining. "
                "We assume that labelled attack data is available, which is rarely true in operational networks. "
                "It remains unclear how the ensemble performs against adversarial evasion attacks.",
            ]),
            ("5. Conclusion", [
                "Cost-sensitive ensembles are a strong, interpretable alternative to deep models for imbalanced intrusion detection. "
                "In future work we will study online learning for concept drift in network traffic.",
            ]),
            ("References", [
                "[1] N. Moustafa and J. Slay. UNSW-NB15: a comprehensive data set. 2015.",
                "[2] L. Breiman. Random forests. Machine Learning, 2001.",
                "[3] T. Chen and C. Guestrin. XGBoost: a scalable tree boosting system. 2016.",
            ]),
        ],
    },
    {
        "slug": "transformer_summ",
        "title": "Section-Aware Transformers for Scientific Document Summarization",
        "authors": "Sofia Martinez, Omar Haddad and Grace Liu",
        "affil": "Institute for Language Technologies, Westfield University",
        "venue": "Proceedings of the 2024 Conference on Natural Language Processing",
        "two_column": False,
        "keywords": "summarization; transformer; scientific documents; natural language processing",
        "abstract": (
            "Summarizing long scientific papers is difficult because important information is spread across sections. "
            "We introduce a section-aware Transformer that encodes document structure with section embeddings. "
            "On the arXiv and PubMed summarization benchmarks, our model improves ROUGE-L by 2.3 points over a BART baseline. "
            "Human evaluation shows that summaries are rated more faithful in 71% of comparisons."
        ),
        "sections": [
            ("1. Introduction", [
                "Researchers face an overwhelming volume of publications, and reading full papers is time consuming. "
                "Abstractive summarization models such as BART and PEGASUS have improved fluency, but they ignore document structure. "
                "This paper addresses the problem of summarizing long documents whose key content is distributed across sections. "
                "We propose a section-aware Transformer that adds learned section embeddings to token representations.",
            ]),
            ("2. Method", [
                "Our model extends BART-large with a section embedding layer and a hierarchical attention mechanism. "
                "We fine-tune the model on the arXiv dataset and the PubMed dataset with a maximum input length of 4096 tokens. "
                "Training uses 8 NVIDIA A100 GPUs for 72 hours.",
            ]),
            ("3. Experiments", [
                "Our model achieves ROUGE-L of 41.2 on arXiv and 43.5 on PubMed, improving over BART by 2.3 and 1.9 points respectively. "
                "In human evaluation with 3 annotators, our summaries were preferred for faithfulness in 71% of comparisons. "
                "Ablation studies show that removing section embeddings reduces ROUGE-L by 1.6 points.",
            ]),
            ("4. Limitations", [
                "Our approach is computationally expensive and requires substantial GPU memory for long inputs. "
                "The evaluation is limited to English papers from arXiv and PubMed. "
                "ROUGE metrics may not capture factual consistency, and the human evaluation used a small sample of 50 documents.",
            ]),
            ("5. Conclusion", [
                "Section-aware encoding improves both automatic and human-judged summary quality. "
                "Future research should explore multilingual scientific summarization and efficient attention for longer documents.",
            ]),
            ("References", [
                "[1] M. Lewis et al. BART: denoising sequence-to-sequence pre-training. 2020.",
                "[2] A. Cohan et al. A discourse-aware attention model for abstractive summarization of long documents. 2018.",
            ]),
        ],
    },
    {
        "slug": "defect_prediction",
        "title": "Predicting Software Defects with Code Metrics and Developer Activity",
        "authors": "Thomas Berg and Leila Ahmadi",
        "affil": "Software Engineering Group, Lakeside University",
        "venue": "Proceedings of the 2021 International Conference on Software Engineering",
        "two_column": False,
        "keywords": "defect prediction; software metrics; mining software repositories",
        "abstract": (
            "Software defect prediction helps teams prioritise testing effort. "
            "This study investigates whether developer activity features improve defect prediction beyond static code metrics. "
            "Using data from 12 open-source Java projects, a logistic regression model with activity features achieves an AUC of 0.83, "
            "compared with 0.76 for code metrics alone."
        ),
        "sections": [
            ("1. Introduction", [
                "Testing resources are limited, so identifying defect-prone files early is valuable. "
                "We aim to determine whether developer activity, such as commit frequency and ownership, adds predictive value. "
                "We present an empirical study across 12 open-source projects mined from GitHub.",
            ]),
            ("2. Research Methodology", [
                "We collect 48,000 file-level instances from 12 Apache Java projects. "
                "We use logistic regression and Random Forest classifiers and evaluate with 10-fold cross-validation. "
                "We surveyed 30 developers to validate the relevance of the activity features.",
            ]),
            ("3. Results", [
                "Logistic regression with activity features achieves an AUC of 0.83, compared with 0.76 for code metrics alone. "
                "Ownership and recent churn are the most important predictors. Random Forest achieves a similar AUC of 0.82.",
            ]),
            ("4. Threats to Validity", [
                "Our findings are limited to Java projects from the Apache ecosystem and may not generalize to industrial or closed-source settings. "
                "Defect labels were derived from issue trackers and may contain noise.",
            ]),
            ("5. Conclusion", [
                "Developer activity features meaningfully improve defect prediction. Future work will study cross-project prediction.",
            ]),
            ("References", [
                "[1] T. Zimmermann et al. Cross-project defect prediction. 2009.",
                "[2] C. Bird et al. Don't touch my code! Examining the effects of ownership on software quality. 2011.",
            ]),
        ],
    },
]


FILLER = [
    "Readers interested in replicating this setup can follow the procedure described here step by step.",
    "We keep notation consistent throughout so that each quantity is defined once before use.",
    "Implementation choices were made to keep the comparison fair across every configuration we tested.",
    "Hyperparameters were selected on held-out validation folds rather than on the final test split.",
    "Additional qualitative examples appear in the supplementary appendix accompanying this manuscript.",
    "Each experiment was repeated with identical preprocessing to avoid confounding pipeline differences.",
    "Terminology follows common usage in the community to ease comparison with earlier publications.",
    "Where applicable, numbers are rounded to one decimal place for readability in the running text.",
    "The overall structure mirrors standard reporting guidelines adopted by many venues in this field.",
    "Practical deployment considerations are revisited briefly when we discuss the broader implications.",
    "Unless stated otherwise, all reported values refer to the held-out evaluation partition only.",
    "Throughout the paper, figures summarise trends while tables report exact measured quantities.",
]


def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontSize=17, leading=21, spaceAfter=6),
        "author": ParagraphStyle("a", parent=ss["Normal"], fontSize=10.5, alignment=1, spaceAfter=2),
        "affil": ParagraphStyle("af", parent=ss["Normal"], fontSize=9, alignment=1, spaceAfter=2),
        "venue": ParagraphStyle("v", parent=ss["Normal"], fontSize=8.5, alignment=1, spaceAfter=10, textColor="#555555"),
        "h": ParagraphStyle("h", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=12.5, spaceAfter=6, alignment=4),
    }


def build_pdf(paper: dict) -> bytes:
    buf = io.BytesIO()
    st = _styles()
    doc = BaseDocTemplate(buf, pagesize=letter, title=paper["title"], author=paper["authors"].replace(" and ", ", "),
                          leftMargin=0.8 * inch, invariant=1, rightMargin=0.8 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch)
    W, H = letter
    usable_w = W - 1.6 * inch
    header_h = 2.0 * inch
    if paper.get("two_column"):
        gap = 0.3 * inch
        col_w = (usable_w - gap) / 2
        first = [Frame(0.8 * inch, H - 0.8 * inch - header_h, usable_w, header_h, id="hdr"),
                 Frame(0.8 * inch, 0.8 * inch, col_w, H - 1.6 * inch - header_h, id="c1"),
                 Frame(0.8 * inch + col_w + gap, 0.8 * inch, col_w, H - 1.6 * inch - header_h, id="c2")]
        later = [Frame(0.8 * inch, 0.8 * inch, col_w, H - 1.6 * inch, id="l1"),
                 Frame(0.8 * inch + col_w + gap, 0.8 * inch, col_w, H - 1.6 * inch, id="l2")]
    else:
        first = [Frame(0.8 * inch, 0.8 * inch, usable_w, H - 1.6 * inch, id="one")]
        later = first

    def footer(canvas, d):
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(W / 2, 0.45 * inch, str(d.page))
        canvas.drawString(0.8 * inch, H - 0.5 * inch, "Synthetic sample paper - PaperMind test fixture")

    doc.addPageTemplates([PageTemplate("first", frames=first, onPage=footer, autoNextPageTemplate="later"),
                          PageTemplate("later", frames=later, onPage=footer)])
    story = [Paragraph(paper["title"], st["title"]), Paragraph(paper["authors"], st["author"]),
             Paragraph(paper["affil"], st["affil"]), Paragraph(paper["venue"], st["venue"])]
    if paper.get("two_column"):
        story.append(FrameBreak())
    story += [Paragraph("Abstract", st["h"]), Paragraph(paper["abstract"], st["body"]),
              Paragraph(f"Keywords: {paper['keywords']}", st["body"]), Spacer(1, 4)]
    import itertools
    filler_idx = itertools.count()
    for heading, paras in paper["sections"]:
        story.append(Paragraph(heading, st["h"]))
        for p in paras:
            story.append(Paragraph(p, st["body"]))
            # pad with varied filler so papers span several pages without repeated phrases
            if not any(w in heading for w in ("References", "Limitations", "Threats", "Discussion", "Conclusion")):
                story.append(Paragraph(FILLER[next(filler_idx) % len(FILLER)], st["body"]))
    doc.build(story)
    return buf.getvalue()


def write_samples(out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in PAPERS:
        path = out / f"{p['slug']}.pdf"
        path.write_bytes(build_pdf(p))
        paths.append(path)
    return paths


if __name__ == "__main__":
    for path in write_samples(Path(__file__).resolve().parent.parent / "data" / "samples"):
        print("wrote", path)
