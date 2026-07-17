# Earnings Intelligence Tool

A RAG-based financial analysis tool that processes earnings call transcripts and reports to detect divergence between management sentiment and actual financial results.

## What it does
- Ingests multiple earnings call PDFs simultaneously
- Enables natural language querying across all documents
- Detects divergence between management language and actual numbers
- Generates investment signals based on sentiment vs performance analysis

## Key Finding
JPMorgan Q2 2026 — management bullish on 15% revenue growth but expenses also grew 15%, suggesting margin compression not highlighted in the call. Medium divergence score flagged automatically.

## Tech Stack
- RAG pipeline: LangChain, ChromaDB, HuggingFace embeddings
- LLM: Groq (Llama 3.3 70B)
- UI: Streamlit
- Language: Python 3.13

## Run Locally
git clone https://github.com/pankajdawani/earnings-intelligence-chatbot.git
cd earnings-intelligence-chatbot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py

## Live Demo
https://earnings-chatbot-771249737445.europe-west1.run.app
