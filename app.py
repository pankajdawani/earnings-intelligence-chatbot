import streamlit as st
import os
from dotenv import load_dotenv
from rag.pdf_processor import load_pdfs, chunk_documents
from rag.embeddings import create_vectorstore, load_vectorstore
from rag.retriever import get_answer, get_divergence_analysis

load_dotenv()

# Page config
st.set_page_config(
    page_title="Earnings Intelligence Tool",
    page_icon="📈",
    layout="wide"
)

st.title("Earnings Intelligence Tool")
st.markdown("Analyse earnings call transcripts and reports using AI")
st.divider()

# Initialise vector store
@st.cache_resource
def initialise_vectorstore():
    if os.path.exists("./chroma_db"):
        st.info("Loading existing vector store...")
        return load_vectorstore()
    else:
        st.info("Creating vector store from PDFs...")
        documents = load_pdfs("sourcefiles")
        chunks = chunk_documents(documents)
        return create_vectorstore(chunks)

vectorstore = initialise_vectorstore()

# Tabs
tab1, tab2, tab3 = st.tabs([
    "Ask Questions",
    "Divergence Analysis",
    "Source Documents"
])

# Tab 1 — Q&A
with tab1:
    st.header("Ask Questions")
    st.markdown("Ask anything about the uploaded earnings reports and transcripts")

    question = st.text_input(
        "Your question",
        placeholder="What was JPMorgan's net income in Q2 2026?"
    )

    if st.button("Get Answer", type="primary"):
        if question:
            with st.spinner("Searching documents and generating answer..."):
                answer = get_answer(vectorstore, question)
            st.success("Answer")
            st.write(answer)
        else:
            st.warning("Please enter a question")

    # Example questions
    st.subheader("Example questions")
    examples = [
        "What was JPMorgan's revenue in Q2 2026?",
        "What did Morgan Stanley's CEO say about wealth management?",
        "Compare JPMorgan and Morgan Stanley's ROTCE",
        "What risks did JPMorgan flag in Q2 2026?"
    ]
    for example in examples:
        if st.button(example):
            with st.spinner("Generating answer..."):
                answer = get_answer(vectorstore, example)
            st.success("Answer")
            st.write(answer)

# Tab 2 — Divergence Analysis
with tab2:
    st.header("Divergence Analysis")
    st.markdown("""
    Detects when management language contradicts actual financial numbers.
    A high divergence score may indicate hidden risks or opportunities.
    """)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Analyse Morgan Stanley", type="primary", use_container_width=True):
            with st.spinner("Analysing Morgan Stanley..."):
                analysis = get_divergence_analysis(vectorstore, "Morgan Stanley")
            st.subheader("Morgan Stanley Analysis")
            st.write(analysis)

    with col2:
        if st.button("Analyse JPMorgan", type="primary", use_container_width=True):
            with st.spinner("Analysing JPMorgan..."):
                analysis = get_divergence_analysis(vectorstore, "JPMorgan Chase")
            st.subheader("JPMorgan Analysis")
            st.write(analysis)

    # Custom company
    st.divider()
    custom_company = st.text_input(
        "Or analyse a specific company",
        placeholder="e.g. Goldman Sachs"
    )
    if st.button("Analyse Custom Company"):
        if custom_company:
            with st.spinner(f"Analysing {custom_company}..."):
                analysis = get_divergence_analysis(vectorstore, custom_company)
            st.subheader(f"{custom_company} Analysis")
            st.write(analysis)

# Tab 3 — Source Documents
with tab3:
    st.header("Source Documents")
    st.markdown("Documents currently loaded in the system")

    sourcefiles = os.listdir("sourcefiles")
    for f in sourcefiles:
        st.write(f"- {f}")

    st.divider()
    st.subheader("Vector Store Stats")
    st.write(f"Total vectors stored: {vectorstore._collection.count()}")
    st.write(f"Embedding model: {os.getenv('HUGGINGFACE_MODEL', 'all-MiniLM-L6-v2')}")
    st.write(f"LLM: Groq — llama-3.3-70b-versatile")