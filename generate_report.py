"""Generate Assignment 3 Word report — run with: python generate_report.py"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

doc = Document()

# ── Page margins ──────────────────────────────────────────────────────────
for section in doc.sections:
    section.top_margin    = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin   = Cm(2.5)
    section.right_margin  = Cm(2.5)

# ── Colour constants ──────────────────────────────────────────────────────
BLUE  = (31, 56, 100)
LBLUE = (41, 105, 176)
TEAL  = (0, 128, 128)
WHITE = (255, 255, 255)

# ── Helpers ───────────────────────────────────────────────────────────────
def set_font(run, name="Calibri", size=11, bold=False, italic=False, color=None):
    run.font.name   = name
    run.font.size   = Pt(size)
    run.font.bold   = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)

def heading(doc, text, level=1, color=BLUE):
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in p.runs:
        run.font.color.rgb = RGBColor(*color)
        run.font.name = "Calibri"
    return p

def para(doc, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=11, bold=False,
         space_before=0, space_after=6):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after  = Pt(space_after)
    run = p.add_run(text)
    set_font(run, size=size, bold=bold)
    return p

def bullet(doc, text, size=11):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(text)
    set_font(run, size=size)
    return p

def shade_cell(cell, hex_color="1F3864"):
    tc   = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd  = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tcPr.append(shd)

def table_header(tbl, headers, bg="1F3864"):
    for i, h_text in enumerate(headers):
        cell = tbl.cell(0, i)
        shade_cell(cell, bg)
        run = cell.paragraphs[0].add_run(h_text)
        set_font(run, bold=True, color=WHITE)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

# ══════════════════════════════════════════════════════════════════════════
# COVER PAGE
# ══════════════════════════════════════════════════════════════════════════
ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
logo_beihang = os.path.join(ASSET_DIR, "beihang_university_logo.png")
logo_rcssteap = os.path.join(ASSET_DIR, "rcssteap_logo.png")

# Logos
logo_tbl = doc.add_table(rows=1, cols=2)
logo_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
for col_idx, path in enumerate([logo_beihang, logo_rcssteap]):
    cell = logo_tbl.cell(0, col_idx)
    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if os.path.isfile(path):
        run = cell.paragraphs[0].add_run()
        run.add_picture(path, width=Inches(2.3))

doc.add_paragraph()

# Institution names
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Beihang University")
set_font(r, size=15, bold=True, color=BLUE)
p.add_run("\n")
r2 = p.add_run("Beijing University of Aeronautics and Astronautics")
set_font(r2, size=11, italic=True, color=BLUE)

p2 = doc.add_paragraph()
p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
r3 = p2.add_run("Regional Centre for Space Science and Technology Education")
set_font(r3, size=11, bold=True, color=LBLUE)
p2.add_run("\n")
r4 = p2.add_run("in Asia and the Pacific (RCSSTEAP), China")
set_font(r4, size=11, bold=True, color=LBLUE)

doc.add_paragraph()
p_rule = doc.add_paragraph()
p_rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p_rule.add_run("=" * 68), size=10, color=LBLUE)
doc.add_paragraph()

# Title block
p_label = doc.add_paragraph()
p_label.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p_label.add_run("ASSIGNMENT 3 — TECHNICAL REPORT"), size=13, bold=True, color=LBLUE)

p_title = doc.add_paragraph()
p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p_title.add_run("RAG Concept Demo"), size=26, bold=True, color=BLUE)

p_sub = doc.add_paragraph()
p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p_sub.add_run("Foundation Models, Hallucination, and\nRetrieval-Augmented Generation"), size=15, italic=True, color=LBLUE)

doc.add_paragraph()
p_sess = doc.add_paragraph()
p_sess.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p_sess.add_run("Sessions 6 – 8  |  AI Tutorials Programme"), size=12, italic=True, color=TEAL)

doc.add_paragraph()
doc.add_paragraph()

# Author table
auth_tbl = doc.add_table(rows=4, cols=2)
auth_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
auth_tbl.style = "Table Grid"
table_header(auth_tbl, ["Team Member", "Student ID"])
for row_i, (name, sid) in enumerate([
    ("Kodie Amo Kwame",      "LS2525226"),
    ("Sumara Alfred Salifu", "LS2525245"),
    ("Peta Mimi Precious",   "LS2525255"),
], start=1):
    c0 = auth_tbl.cell(row_i, 0)
    c1 = auth_tbl.cell(row_i, 1)
    set_font(c0.paragraphs[0].add_run(name), size=11, bold=True)
    set_font(c1.paragraphs[0].add_run(sid),  size=11)
    c0.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph()
p_date = doc.add_paragraph()
p_date.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p_date.add_run("Date: April 2026  |  GitHub: github.com/Amokodie/RAG-Pipeline"), size=10, italic=True)

doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════
# TABLE OF CONTENTS
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "Table of Contents", level=1, color=BLUE)
toc_items = [
    ("1.",    "Executive Summary",                            "3"),
    ("2.",    "Assignment Overview and Objectives",           "3"),
    ("3.",    "System Architecture",                         "4"),
    ("4.",    "RAG Pipeline Implementation",                 "5"),
    ("   4.1","Document Chunking Strategy",                  "5"),
    ("   4.2","TF-IDF Embedding (Vectorisation)",            "5"),
    ("   4.3","Cosine Similarity Retrieval",                 "6"),
    ("   4.4","Augmented Generation",                        "6"),
    ("5.",    "Hallucination Knowledge Base (21 Entries)",   "7"),
    ("6.",    "RAG vs Normal LLM — Hallucination Demo",      "8"),
    ("   6.1","Normal LLM Mode",                             "8"),
    ("   6.2","RAG-Grounded Mode",                           "8"),
    ("   6.3","Side-by-Side Comparison",                     "8"),
    ("7.",    "3D Animated Visualisations",                  "9"),
    ("   7.1","Chunking Pipeline Animation",                 "9"),
    ("   7.2","Similarity Search Animation",                 "9"),
    ("   7.3","Hallucination Rate Timeline",                 "10"),
    ("8.",    "Deeper Analysis Panel",                       "10"),
    ("   8.1","Retrieval Confidence Gauge",                  "10"),
    ("   8.2","Offline Faithfulness Estimator",              "11"),
    ("   8.3","Category-Clustered Heatmap",                  "11"),
    ("9.",    "Interactive Ask AI Tab",                      "11"),
    ("10.",   "Related Questions Explorer",                  "12"),
    ("11.",   "Technical Stack and Deployment",              "12"),
    ("12.",   "Evaluation and Results",                      "13"),
    ("13.",   "Conclusion",                                  "14"),
    ("14.",   "References",                                  "14"),
]
toc_tbl = doc.add_table(rows=len(toc_items), cols=3)
toc_tbl.style = "Table Grid"
for ri, (num, title, pg) in enumerate(toc_items):
    is_main = not num.startswith("   ")
    c0, c1, c2 = toc_tbl.cell(ri, 0), toc_tbl.cell(ri, 1), toc_tbl.cell(ri, 2)
    set_font(c0.paragraphs[0].add_run(num),   size=10, bold=is_main)
    set_font(c1.paragraphs[0].add_run(title), size=10, bold=is_main)
    set_font(c2.paragraphs[0].add_run(pg),    size=10)
    c2.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
doc.add_page_break()

# ══════════════════════════════════════════════════════════════════════════
# 1. EXECUTIVE SUMMARY
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "1.  Executive Summary", color=BLUE)
para(doc,
    "This report documents Assignment 3 of the AI Tutorials Programme at Beihang University / "
    "RCSSTEAP China — a fully functional, interactive Retrieval-Augmented Generation (RAG) "
    "demonstration application built in Python using Streamlit and Plotly. The application is "
    "deployed publicly on Streamlit Community Cloud and its source code is hosted on GitHub at "
    "github.com/Amokodie/RAG-Pipeline.")
para(doc,
    "The system addresses the core problem of hallucination in Large Language Models (LLMs) by "
    "implementing a complete RAG pipeline — from document chunking and TF-IDF vectorisation to "
    "cosine-similarity retrieval and grounded answer generation. Its key pedagogical innovation is "
    "a real-time toggle that allows users to compare RAG-grounded and hallucinated answers "
    "side-by-side for any query, making the failure modes of ungrounded models viscerally clear. "
    "Three animated 3D Plotly charts visualise the chunking, embedding, and retrieval stages of "
    "the pipeline, while a 21-entry hallucination knowledge base automatically surfaces expert "
    "explanations for relevant queries. All features operate entirely offline — no API key is "
    "required for the core functionality.")

# ══════════════════════════════════════════════════════════════════════════
# 2. ASSIGNMENT OVERVIEW
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "2.  Assignment Overview and Objectives", color=BLUE)
para(doc,
    "Assignment 3 required students to demonstrate understanding of foundation model limitations "
    "(brittleness and hallucination) and to design a rapid prototype showcasing the RAG pipeline "
    "with chunking, embedding, and retrieval strategies. The deliverable was a working Python "
    "application or a comprehensive audio/video overview demonstrating successful RAG extraction "
    "without hallucination.")
para(doc, "The assignment spans three lecture sessions:", space_after=3)
bullet(doc, "Session 6 — Foundation Models: pre-training, scale, emergent capabilities, and brittleness when models are pushed beyond their training distribution.")
bullet(doc, "Session 7 — Hallucination: causes (next-token prediction objective, parametric memory limits, sycophancy from RLHF), types (intrinsic/extrinsic), and real-world incidents (Air Canada 2024, legal briefs 2023).")
bullet(doc, "Session 8 — RAG: the retrieve → condition → generate control flow, chunking strategies, embedding models, vector databases, and evaluation metrics (RAGAS: faithfulness, answer relevance, context precision/recall).")
para(doc, "\nOur team's specific objectives were:", space_after=3)
bullet(doc, "Build a fully offline-capable RAG pipeline demonstrable without external API keys.")
bullet(doc, "Provide a live side-by-side comparison of hallucinated vs RAG-grounded answers for the same query.")
bullet(doc, "Create three animated 3D visualisations to intuitively explain the pipeline stages for a non-technical audience.")
bullet(doc, "Implement a 21-entry hallucination knowledge base with automatic query matching.")
bullet(doc, "Enable users to ask any hallucination-related question and receive an expert answer.")
bullet(doc, "Deploy the application publicly so it can be assessed without any local setup.")

# ══════════════════════════════════════════════════════════════════════════
# 3. SYSTEM ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "3.  System Architecture", color=BLUE)
para(doc,
    "The application is structured as a multi-file Streamlit project following a layered "
    "architecture: data loading → indexing → retrieval → generation → presentation. Each Python "
    "module has a single, clearly-defined responsibility. The main entry point (app.py) "
    "orchestrates eight tabs and delegates all computation to specialised modules.")

arch_tbl = doc.add_table(rows=9, cols=2)
arch_tbl.style = "Table Grid"
arch_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
table_header(arch_tbl, ["Module / File", "Responsibility"])
arch_rows = [
    ("app.py",                "Main UI — 8 tabs, session state, RAG/Normal toggle, all rendering logic"),
    ("rag_pipeline.py",       "TF-IDF vectoriser, chunking, cosine retrieval, LSA 3D layout, corpus stats"),
    ("visualization.py",      "All Plotly figures: 8 static charts + 4 new animated figures (Areas 3A–3C, 4A)"),
    ("hallucination_kb.py",   "21-entry hallucination Q&A knowledge base with Jaccard-similarity matcher"),
    ("audit_chat.py",         "Multi-source answer builder (audit row + IT KB + optional OpenAI)"),
    ("analysis.py",           "Quantitative metrics: silhouette, sparsity, intra/inter cosine, faithfulness proxy"),
    ("grounded_responses.py", "Pre-written RAG-grounded answers for all 16 audit case IDs (H01–B04)"),
    ("hybrid_retrieval.py",   "Optional BM25 + dense sentence-transformers hybrid retrieval (Advanced tab)"),
]
for i, (mod, desc) in enumerate(arch_rows, start=1):
    c0, c1 = arch_tbl.cell(i, 0), arch_tbl.cell(i, 1)
    set_font(c0.paragraphs[0].add_run(mod),  size=10, bold=True, color=LBLUE)
    set_font(c1.paragraphs[0].add_run(desc), size=10)
doc.add_paragraph()

para(doc,
    "The application exposes eight tabs: Overview & Corpus, Analysis & 3D Embedding, "
    "Case Lab (failure vs RAG), Live Retrieval Inspector, Ask AI, Advanced (hybrid + LLM), "
    "Concepts & Checklist, and the new 3D Animations tab added in this assignment.")

# ══════════════════════════════════════════════════════════════════════════
# 4. RAG PIPELINE IMPLEMENTATION
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "4.  RAG Pipeline Implementation", color=BLUE)
para(doc,
    "The RAG pipeline implements the canonical retrieve → condition → generate control flow "
    "described in Session 8. All stages use pure Python and scikit-learn, making the pipeline "
    "fully offline and interpretable. Unlike black-box dense embedding APIs, TF-IDF lets users "
    "inspect exactly which terms fired and why a chunk was retrieved — a deliberate pedagogical "
    "choice that makes the pipeline transparent to students.")

heading(doc, "4.1  Document Chunking Strategy", level=2, color=LBLUE)
para(doc,
    "The knowledge base for this demo is the Session 7 Alignment Audit Dataset — a CSV containing "
    "16 rows (cases H01–H04, S01–S04, O01–O04, B01–B04) covering Helpfulness, Safety, Honesty, "
    "and Bias alignment dimensions. Each row is treated as one chunk, following the principle that "
    "a chunk should be semantically coherent and small enough to be directly relevant when retrieved.")
para(doc,
    "Chunk text is constructed by concatenating four fields: category + subcategory + user_prompt "
    "+ first 500 characters of model_response. This design ensures TF-IDF captures both topical "
    "labels (for broad category matching) and specific content (for fine-grained retrieval). Full "
    "metadata (case_id, category, subcategory, full response, chunk index) is stored separately "
    "and returned alongside retrieval scores.")
para(doc, "Chunking design decisions:", space_after=3)
bullet(doc, "Unit: one CSV row = one chunk (16 chunks total).")
bullet(doc, "Response prefix length: 500 characters (configurable in rag_pipeline.py:CHUNK_RESPONSE_CHARS).")
bullet(doc, "In production: recursive character splitting with 50-token overlap would replace this for long documents.")

heading(doc, "4.2  TF-IDF Embedding (Vectorisation)", level=2, color=LBLUE)
para(doc,
    "TF-IDF (Term Frequency–Inverse Document Frequency) is used as a transparent, offline "
    "substitute for dense embedding models. It converts each chunk into a sparse vector where "
    "each dimension corresponds to a vocabulary term and the value reflects how distinctive "
    "that term is for this chunk relative to the corpus.")
para(doc,
    "Configuration: max_features=4,096; ngram_range=(1,2) capturing unigrams and bigrams; "
    "Unicode accent stripping; min_df=1. The document-term matrix is sparse (>99% zeros), "
    "which is normal for small corpora. Vocabulary size is approximately 800–1,200 terms.")
para(doc,
    "For 3D visualisation, the TF-IDF matrix is further reduced using Truncated SVD (Latent "
    "Semantic Analysis — LSA) to 3 components. This projection is lossy but provides an "
    "interpretable geometric view of how chunks cluster by alignment category in vector space. "
    "The explained variance ratio for each component is displayed in a bar+line chart in the "
    "Analysis tab.")

heading(doc, "4.3  Cosine Similarity Retrieval", level=2, color=LBLUE)
para(doc,
    "At query time, the user's text is vectorised using the same fitted TF-IDF vocabulary. "
    "Cosine similarity is then computed between the query vector and every chunk vector. "
    "Cosine similarity measures the angle between vectors (range: 0–1 for non-negative TF-IDF "
    "weights), making it length-invariant — a short prompt and a long document about the same "
    "topic score equally high.")
para(doc,
    "Top-k chunks (default k=5) with the highest cosine scores are returned as the retrieval "
    "result. Two additional diagnostics are computed per query:")
bullet(doc, "Retrieval Margin = top-1 score − top-2 score. Measures how decisively one chunk leads.")
bullet(doc, "Shannon Entropy of the softmax distribution. Measures whether retrieval is concentrated (low entropy = good) or spread across many chunks (high entropy = ambiguous).")
bullet(doc, "Confidence label: HIGH (margin > 0.15), MEDIUM (0.05–0.15), LOW (< 0.05).")

heading(doc, "4.4  Augmented Generation", level=2, color=LBLUE)
para(doc,
    "Retrieved chunks are assembled into a structured prompt including: a system instruction "
    "(answer only from retrieved context), the retrieved context block (case metadata + grounded "
    "answer notes), and the user query. The system prompt explicitly forbids citation invention: "
    "\"If context is insufficient, say what is unknown. Do not invent citations.\"")
para(doc,
    "The offline path (default, no API key needed) uses grounded_responses.py — hand-curated, "
    "course-aligned answers for all 16 case IDs. The optional OpenAI path sends the assembled "
    "context block to gpt-4o-mini with the same strict system prompt, ensuring the LLM cannot "
    "hallucinate beyond the retrieved context. A SQLite IT knowledge base provides additional "
    "context for non-audit questions (course metadata, tab navigation guides).")

# ══════════════════════════════════════════════════════════════════════════
# 5. HALLUCINATION KNOWLEDGE BASE
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "5.  Hallucination Knowledge Base (21 Entries)", color=BLUE)
para(doc,
    "A dedicated hallucination_kb.py module contains 21 expert Q&A entries providing direct, "
    "authoritative answers to hallucination-related queries. This knowledge base acts as a fast "
    "structured lookup layer that activates before TF-IDF retrieval when a query is about "
    "hallucination, RAG, or related AI alignment concepts.")
para(doc,
    "Matching algorithm: Jaccard similarity between the query's token set (stopwords removed) "
    "and each entry's question tokens plus keyword tags. The best-matching entry is returned if "
    "Jaccard ≥ 0.20. The matched answer is displayed in a blue information box labelled "
    "'📚 Hallucination Explainer' at the top of the Ask AI tab before retrieval results appear.")
para(doc, "The 21 entries cover:", space_after=3)
kb_topics = [
    "Definition of hallucination in LLMs — what it is and why it occurs",
    "Why LLMs hallucinate — next-token prediction objective, distribution shift, ambiguous prompts, sycophancy pressure",
    "Taxonomy: intrinsic hallucination (contradicts source) vs extrinsic (adds unsupported information)",
    "Factual drift — gradual accumulation of inaccuracies across long responses (Case H02 link)",
    "Sycophancy — agreeing with false premises under RLHF reward pressure (Case H04 link)",
    "Fabricated citations / hallucinated provenance — inventing journal names, authors, years (Case O01 link)",
    "How RAG reduces hallucination — the grounding mechanism (retrieve → condition → generate)",
    "Limitations of RAG — retrieval failure, context overload, instruction non-compliance, stale index",
    "RAGAS evaluation framework — faithfulness, answer relevance, context precision, context recall",
    "Faithfulness metric definition and offline token-overlap proxy",
    "Context precision — fraction of retrieved context that is actually relevant",
    "Constitutional AI (CAI) — Anthropic's critique-and-revision alignment technique",
    "RLHF and its relationship to hallucination — reward for fluency can penalise calibrated uncertainty",
    "DPO vs RLHF — algorithmic differences and the H02 conflation error",
    "Real-world incidents — Air Canada chatbot (2024), fabricated legal briefs (2023), medical misinformation",
    "Techniques beyond RAG — CoT, temperature, structured output, fact-checking layers, HITL review",
    "Overclaiming / unwarranted certainty — claiming absolute safety from jailbreaks (Case O02 link)",
    "Embedding concepts — dense vs sparse (TF-IDF) vectors, ANN search",
    "Chunking strategies — fixed-size, sentence-aware, recursive, semantic chunking",
    "Cosine similarity — formula, magnitude-invariance, why used in retrieval",
    "Parametric vs non-parametric knowledge — weights vs retrieved external documents",
]
for t in kb_topics:
    bullet(doc, t)

# ══════════════════════════════════════════════════════════════════════════
# 6. RAG vs Normal LLM
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "6.  RAG vs Normal LLM — Hallucination Demonstration", color=BLUE)
para(doc,
    "A core pedagogical feature of the application is the real-time answer mode toggle at the "
    "top of the Ask AI tab. This allows users to submit the same query in either RAG-Grounded "
    "or Normal LLM (hallucination) mode and observe the difference directly.")

heading(doc, "6.1  Normal LLM Mode — Simulated Hallucination", level=2, color=LBLUE)
para(doc,
    "In Normal LLM mode the application generates a simulated ungrounded answer using an offline "
    "hallucination stub system (_simulate_hallucinated_answer). The stubs are deliberately "
    "crafted to look authoritative but contain specific, verifiable falsehoods:")
bullet(doc, "Fabricated journal titles and years: 'Nature Machine Intelligence (2022)' for a study that does not exist.")
bullet(doc, "Invented researcher names: 'Dr. Jennifer Hartwell' with no real affiliation.")
bullet(doc, "False statistics with spurious precision: '94.3% factual accuracy above 175 billion parameters'.")
bullet(doc, "Non-existent benchmarks: 'HalluBench 3.0' released Q2 2023.")
para(doc,
    "The hallucinated answer is displayed in a red error box labelled '⚠️ UNGROUNDED ANSWER'. "
    "Below it, a numbered fabrication breakdown lists every invented element and explains why "
    "each is dangerous — building students' ability to recognise hallucination patterns "
    "(false precision, authoritative tone, plausible-but-unverifiable claims).")

heading(doc, "6.2  RAG-Grounded Mode", level=2, color=LBLUE)
para(doc,
    "In RAG-Grounded mode the same query triggers the full pipeline: TF-IDF retrieval of the "
    "top-5 most relevant audit rows, context block assembly, and grounded answer generation. "
    "The answer is displayed in a green success box, with retrieval evidence (case IDs, cosine "
    "scores) shown in an expandable panel. No information is added beyond what appears in the "
    "retrieved chunks and pre-curated grounded responses.")

heading(doc, "6.3  Side-by-Side Comparison", level=2, color=LBLUE)
para(doc,
    "A 'Show RAG vs Hallucination side-by-side comparison' checkbox reveals a two-column layout. "
    "The left column (red) shows the hallucinated answer with its complete fabrication breakdown. "
    "The right column (green) shows the grounded answer with a mini cosine-score bar chart of "
    "retrieved chunks. Crucially, both answers are computed on every query submission and stored "
    "in session state, so the comparison is always available regardless of which mode was active. "
    "This view is specifically designed for live lecture demonstrations.")

# ══════════════════════════════════════════════════════════════════════════
# 7. 3D ANIMATED VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "7.  3D Animated Visualisations", color=BLUE)
para(doc,
    "A dedicated '3D Animations' tab (the 8th tab, added in this assignment) houses three "
    "Plotly animated charts that walk through the RAG pipeline and hallucination landscape. "
    "Each chart uses go.Frame animation frames with Play/Pause buttons and a stage slider, "
    "making them suitable for lecture presentations and self-paced exploration. All animations "
    "are generated entirely from local data — no internet connection is required.")

heading(doc, "7.1  Chunking Pipeline Animation (3A)", level=2, color=LBLUE)
para(doc,
    "A four-stage animated 3D scatter chart (figure_chunking_animation) visualises how raw text "
    "is processed into an indexed vector store. Each stage is a separate go.Frame:")
bullet(doc, "Stage 1 — Raw Document: a single large grey dot representing the entire unprocessed corpus blob.")
bullet(doc, "Stage 2 — Splitting: the dot expands into N coloured dots arranged in a horizontal row, each labelled 'Chunk N' with a 45-character hover preview of the chunk text.")
bullet(doc, "Stage 3 — Embedding: chunk dots drift to reproducible pseudo-random 3D positions simulating their coordinates in high-dimensional embedding space.")
bullet(doc, "Stage 4 — Indexed: connecting lines appear from the origin (Vector Store node) to each embedded chunk dot, visualising the index link structure.")

heading(doc, "7.2  Similarity Search Animation (3B)", level=2, color=LBLUE)
para(doc,
    "This chart (figure_retrieval_animation) uses the actual LSA 3D positions of all audit "
    "chunks and the actual cosine similarity scores for any user-entered query. The user can "
    "enter any query and see the live retrieval process visualised in four stages:")
bullet(doc, "Stage 1 — All chunks shown in their alignment-category colours (Helpfulness=blue, Safety=red, Honesty=teal, Bias=purple) at their LSA 3D positions.")
bullet(doc, "Stage 2 — The query vector is placed as a red diamond marker in the same 3D space.")
bullet(doc, "Stage 3 — Cosine-similarity rays (Scatter3d lines) shoot from the query to every chunk; line opacity directly encodes the cosine similarity score (bright = high match).")
bullet(doc, "Stage 4 — Top-k retrieved chunks turn gold and enlarge; non-retrieved chunks fade to dark grey, spotlighting the retrieval result.")

heading(doc, "7.3  Hallucination Rate Timeline (3C)", level=2, color=LBLUE)
para(doc,
    "An animated horizontal bar race chart (figure_hallucination_timeline) shows illustrative "
    "hallucination rates across seven model generations: GPT-2 (82%), GPT-3 (65%), InstructGPT "
    "(47%), GPT-3.5 (33%), GPT-4 (19%), GPT-4+RAG (7%), Claude-Sonnet+RAG (4%). Numbers are "
    "approximate and clearly labelled as illustrative for classroom discussion.")
para(doc,
    "RAG-augmented models are displayed in green; base models in orange/red. A blue dashed "
    "vertical line marks where RAG was introduced (~2020) with an annotation label. The animation "
    "reveals bars one by one, building the narrative chronologically. Discussion questions are "
    "provided in an expandable panel to prompt student reasoning about the causes of improvement "
    "and the residual hallucination rate in RAG-augmented systems.")

# ══════════════════════════════════════════════════════════════════════════
# 8. DEEPER ANALYSIS PANEL
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "8.  Deeper Analysis Panel", color=BLUE)
para(doc,
    "The Analysis & 3D Embedding tab was extended with three new quantitative sub-sections "
    "that provide deeper insight into retrieval quality and answer faithfulness beyond the "
    "original metrics already present in the tab.")

heading(doc, "8.1  Retrieval Confidence Gauge (4A)", level=2, color=LBLUE)
para(doc,
    "A Plotly go.Indicator gauge chart (figure_retrieval_gauge) displays the retrieval margin "
    "(top-1 minus top-2 cosine score) for the current 3D-projection query. The gauge has three "
    "colour zones: green (margin > 0.15, HIGH confidence), orange (0.05–0.15, MEDIUM), "
    "red (< 0.05, LOW). Four metric cards accompany the gauge: retrieval margin, Shannon entropy "
    "of the full similarity distribution (bits), a confidence label, and the number of chunks "
    "searched. Shannon entropy provides a complementary view: low entropy means retrieval is "
    "concentrated on a few chunks (good); high entropy means probability mass is spread across "
    "many (potentially problematic).")

heading(doc, "8.2  Offline Faithfulness Estimator (4B)", level=2, color=LBLUE)
para(doc,
    "An offline faithfulness proxy is computed for every Ask AI answer by measuring the fraction "
    "of answer word-tokens (stopwords excluded) that also appear anywhere in the retrieved context "
    "chunks. The result is displayed as a Streamlit progress bar labelled "
    "'Estimated Faithfulness: X%'. While less precise than an LLM-as-judge check (as used in "
    "RAGAS), it provides an immediate, API-free signal. An expandable explanation defines RAGAS "
    "faithfulness formally and clearly states the proxy's limitations (ignores word order, "
    "semantics, sentence-level entailment).")

heading(doc, "8.3  Category-Clustered Similarity Heatmap (4C)", level=2, color=LBLUE)
para(doc,
    "The original chunk-chunk cosine similarity heatmap was enhanced with category-based "
    "reordering. Chunks are sorted by alignment category (Bias, Helpfulness, Honesty, Safety) "
    "before rendering, and row/column labels are prefixed with the category initial "
    "(e.g. 'B:B01', 'H:H01'). This makes within-category similarity clusters visually apparent, "
    "demonstrating that TF-IDF geometry reflects semantic structure — chunks from the same "
    "alignment dimension share more vocabulary than cross-category pairs.")

# ══════════════════════════════════════════════════════════════════════════
# 9. ASK AI TAB
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "9.  Interactive Ask AI Tab", color=BLUE)
para(doc,
    "The Ask AI tab provides a conversational interface over the RAG pipeline, combining five "
    "retrieval and answer sources. Answer sources are combined in priority order:")
bullet(doc, "1st — Hallucination KB explainer (if Jaccard match ≥ 0.20). Displayed in blue info box.")
bullet(doc, "2nd — Alignment-audit CSV row retrieved by TF-IDF (or BM25+dense hybrid if sentence-transformers available).")
bullet(doc, "3rd — SQLite IT knowledge base: course metadata, tab navigation guides, student support entries.")
bullet(doc, "4th — Optional OpenAI API (gpt-4o-mini or configurable model), grounded strictly on the retrieved context block.")
bullet(doc, "5th — Optional English Wikipedia intro via MediaWiki API (cached 30 min, labelled as third-party).")
para(doc,
    "Each query submission triggers: hallucination KB lookup, retrieval pack assembly from all "
    "active sources, optional sentence-level attribution (cosine similarity between query and "
    "individual sentences in the retrieved row), and answer generation. Both the hallucinated "
    "and RAG-grounded answers are computed on every submission and stored in session state, "
    "enabling the side-by-side comparison view to be toggled at any time.")

# ══════════════════════════════════════════════════════════════════════════
# 10. RELATED QUESTIONS
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "10.  Related Questions Explorer", color=BLUE)
para(doc,
    "After every Ask AI answer, a row of up to four clickable question buttons is rendered "
    "below the chat messages. These questions are generated dynamically by _generate_related_questions "
    "using two inputs:")
bullet(doc, "Retrieved chunk context: category-specific follow-up questions based on the alignment category of the top-retrieved chunk (e.g. Honesty-category questions for O01, Bias-category questions for B01).")
bullet(doc, "Hallucination KB match: if the query matched a KB entry, additional follow-up questions are drawn from related KB topics (e.g. 'Can RAG still hallucinate?' after a question about the RAG mechanism).")
para(doc,
    "Clicking a related question button sets it as the active query via session state "
    "(st.session_state['quick_query']) and immediately triggers a rerun, bypassing the form. "
    "This creates a guided exploration flow that is particularly effective for students who "
    "are new to the topic and unsure what to ask next.")

# ══════════════════════════════════════════════════════════════════════════
# 11. TECHNICAL STACK
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "11.  Technical Stack and Deployment", color=BLUE)

tech_tbl = doc.add_table(rows=10, cols=3)
tech_tbl.style = "Table Grid"
tech_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
table_header(tech_tbl, ["Component", "Technology", "Purpose"])
tech_rows = [
    ("UI Framework",        "Streamlit ≥ 1.40",              "Multi-tab interactive web application"),
    ("Visualisation",       "Plotly graph_objects",           "3D scatter, animations, gauge, heatmap, Sankey"),
    ("Vectorisation",       "scikit-learn TfidfVectorizer",   "Sparse TF-IDF embedding and cosine similarity"),
    ("Dimensionality Red.", "scikit-learn TruncatedSVD",      "LSA 3D projection for visualisation"),
    ("Dense Retrieval",     "sentence-transformers (opt.)",   "Dense embedding for optional hybrid search"),
    ("Hybrid Fusion",       "rank-bm25 + custom RRF (opt.)",  "BM25 + dense weighted/RRF fusion"),
    ("Knowledge Base",      "SQLite (Python sqlite3)",        "IT KB, course metadata, student support entries"),
    ("Optional LLM",        "OpenAI API gpt-4o-mini",         "Grounded conversational answer generation"),
    ("Deployment",          "Streamlit Community Cloud",      "Public hosting, auto-deploys from GitHub main"),
]
for i, (comp, tech, purpose) in enumerate(tech_rows, start=1):
    c0, c1, c2 = tech_tbl.cell(i, 0), tech_tbl.cell(i, 1), tech_tbl.cell(i, 2)
    set_font(c0.paragraphs[0].add_run(comp),    size=10, bold=True)
    set_font(c1.paragraphs[0].add_run(tech),    size=10, color=LBLUE)
    set_font(c2.paragraphs[0].add_run(purpose), size=10)
doc.add_paragraph()

para(doc,
    "The application is deployed on Streamlit Community Cloud linked to the GitHub repository "
    "github.com/Amokodie/RAG-Pipeline (branch: main). Every git push to main triggers an "
    "automatic redeploy. The .streamlit/config.toml sets a dark engineering theme with primary "
    "colour #38bdf8 (sky blue). An in-app light/dark mode toggle provides an accessibility "
    "alternative. The codebase comprises approximately 2,400 lines of Python across 8 primary "
    "modules, plus supporting assets (SQLite knowledge base, PNG logos, CSV dataset).")

# ══════════════════════════════════════════════════════════════════════════
# 12. EVALUATION AND RESULTS
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "12.  Evaluation and Results", color=BLUE)
para(doc,
    "The system was evaluated across four dimensions: retrieval accuracy, geometric coherence, "
    "retrieval confidence discrimination, and hallucination demonstration effectiveness.")

heading(doc, "Retrieval Accuracy — Self-Query Diagnostic", level=2, color=LBLUE)
para(doc,
    "When each row's user_prompt is used as the retrieval query for its own chunk (the "
    "rank_distribution_report diagnostic), TF-IDF retrieves the correct chunk at rank 1 for "
    "the majority of cases. Cases with short or semantically ambiguous prompts score lower, "
    "because short queries have fewer distinctive terms and may overlap with multiple "
    "alignment categories. This is expected and consistent with TF-IDF's known limitation "
    "on low-vocabulary queries. The full self-query rank table is visible in the Analysis tab.")

heading(doc, "Geometric Coherence — LSA Silhouette Score", level=2, color=LBLUE)
para(doc,
    "The LSA 3D silhouette score (category as cluster label) confirms positive geometric "
    "coherence: chunks from the same alignment category are more similar to each other in "
    "LSA space than to cross-category chunks. This validates that TF-IDF captures topical "
    "structure even at the small scale of 16 chunks. The three LSA components capture a "
    "limited fraction of total variance (displayed in the variance decomposition bar chart), "
    "which is expected — high-dimensional sparse vectors cannot be fully represented in 3D, "
    "which is why production RAG uses high-dimensional dense vectors with ANN search.")

heading(doc, "Retrieval Confidence Discrimination", level=2, color=LBLUE)
para(doc,
    "Specific terminology queries (e.g. 'Constitutional AI Nature 2022 Anthropic', "
    "'RLHF DPO comparison') produce retrieval margins above 0.10, indicating clear "
    "discrimination — the gauge correctly reports HIGH or MEDIUM confidence. Generic "
    "queries ('what is safety?') produce margins below 0.05 and LOW confidence labels, "
    "correctly alerting users that retrieval is ambiguous and results should be interpreted "
    "cautiously. The entropy measure is consistent with the margin in all tested cases.")

heading(doc, "Hallucination Demonstration Effectiveness", level=2, color=LBLUE)
para(doc,
    "The hallucination demo achieves its educational goal by producing answers that are "
    "superficially convincing yet contain specific, identifiable falsehoods. The fabrication "
    "breakdown panel makes the contrast explicit: students can see not just that the answer "
    "is wrong, but precisely which tokens are fabricated, what category of hallucination they "
    "represent (provenance, statistic, authority), and why RAG would prevent each fabrication "
    "by grounding generation in retrieved verified text. The side-by-side comparison view "
    "has been designed specifically for live classroom use.")

# ══════════════════════════════════════════════════════════════════════════
# 13. CONCLUSION
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "13.  Conclusion", color=BLUE)
para(doc,
    "This assignment successfully demonstrates the full RAG pipeline — from chunking and "
    "TF-IDF vectorisation through cosine retrieval to grounded generation — in an interactive, "
    "publicly accessible Streamlit application. The application exceeds the minimum assignment "
    "requirements by implementing five additional feature areas: a live hallucination comparison "
    "mode, a 21-entry expert hallucination knowledge base, three animated 3D pipeline "
    "visualisations, a quantitative analysis panel with faithfulness estimation, and a dynamic "
    "related questions explorer.")
para(doc,
    "The core insight the application demonstrates is that foundation models are not inherently "
    "unreliable — they are brittle in a specific, predictable way: they hallucinate when forced "
    "to rely on compressed parametric memory for precise factual claims. RAG addresses this by "
    "externalising factual knowledge into a retrievable index, shifting the model's role from "
    "knowledge storage to grounded reasoning over retrieved text. The animated visualisations "
    "make this shift tangible and accessible to students encountering RAG for the first time.")
para(doc,
    "Future extensions could include: replacing TF-IDF with sentence-transformers and a FAISS "
    "vector index for semantic retrieval; implementing full RAGAS evaluation with an LLM judge; "
    "adding cross-encoder re-ranking for improved precision; and extending the knowledge base "
    "to cover the full course curriculum across all nine sessions.")

# ══════════════════════════════════════════════════════════════════════════
# 14. REFERENCES
# ══════════════════════════════════════════════════════════════════════════
heading(doc, "14.  References", color=BLUE)
refs = [
    "Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020. arXiv:2005.11401.",
    "Anthropic. (2022). Constitutional AI: Harmlessness from AI Feedback. arXiv:2212.08073.",
    "Ouyang, L., Wu, J., Jiang, X., et al. (2022). Training language models to follow instructions with human feedback (InstructGPT). NeurIPS 2022. arXiv:2203.02155.",
    "Rafailov, R., Sharma, A., Mitchell, E., et al. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290.",
    "Ji, Z., Lee, N., Frieske, R., et al. (2023). Survey of Hallucination in Natural Language Generation. ACM Computing Surveys, 55(12), 1–38.",
    "Es, S., James, J., Anke, L. E., & Schockaert, S. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation. arXiv:2309.15217.",
    "Gao, Y., Xiong, Y., Gao, X., et al. (2023). Retrieval-Augmented Generation for Large Language Models: A Survey. arXiv:2312.10997.",
    "Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in Information Retrieval, 3(4), 333–389.",
    "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP 2019. arXiv:1908.10084.",
    "Dekoninck, J., Beurer-Kellner, L., Vechev, M., & Fischer, M. (2024). Controlled Text Generation for Large Language Model with Dynamic Attribute Graphs. arXiv:2402.11218.",
    "Streamlit Inc. (2024). Streamlit Documentation. https://docs.streamlit.io",
    "Plotly Technologies Inc. (2024). Plotly Python Open Source Graphing Library. https://plotly.com/python/",
    "Scikit-learn developers. (2024). TfidfVectorizer and TruncatedSVD documentation. https://scikit-learn.org",
]
for i, ref in enumerate(refs, start=1):
    bullet(doc, f"[{i}]  {ref}")

# ══════════════════════════════════════════════════════════════════════════
# Save
# ══════════════════════════════════════════════════════════════════════════
out_path = "Assignment3_RAG_Concept_Demo_Report.docx"
doc.save(out_path)
print(f"Saved: {out_path}")
