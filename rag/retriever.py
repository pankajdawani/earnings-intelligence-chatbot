import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize LLM once — not inside function
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0
)

def format_docs(docs):
    """Format retrieved documents with source attribution"""
    return "\n\n".join([
        f"Source: {doc.metadata['source_file']}\n{doc.page_content}"
        for doc in docs
    ])

def get_answer(vectorstore, question):
    """Query ChromaDB and get answer from Groq LLM"""

    print(f"\nQuestion: {question}")

    # Create retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # QA prompt
    prompt = ChatPromptTemplate.from_template("""You are a financial analyst assistant 
analysing earnings call transcripts and reports.
Use the following context to answer the question accurately.
Always mention which company and document the information comes from.
If you don't know the answer from the context, say so clearly.

Context: {context}

Question: {question}

Answer:""")

    # Build RAG chain
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Get answer
    answer = rag_chain.invoke(question)
    print(f"\nAnswer: {answer}")
    return answer


def get_divergence_analysis(vectorstore, company):
    """Detect divergence between management language and actual numbers"""

    print(f"\nAnalysing divergence for: {company}")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    divergence_prompt = ChatPromptTemplate.from_template("""You are a financial analyst 
specialising in detecting divergence between management sentiment and actual financial results.

Analyse the following context for {company}.
Look for cases where:
1. Management uses positive language but numbers show decline
2. Management uses cautious language but numbers show growth
3. Forward guidance contradicts current performance

Context: {context}

Company: {company}

Provide:
1. Management Sentiment: (Bullish/Neutral/Bearish) with key quotes
2. Actual Financial Performance: key metrics with numbers
3. Divergence Score: (High/Medium/Low/None)
4. Divergence Details: specific contradictions found
5. Investment Signal: what this divergence suggests""")

    divergence_chain = (
        {"context": retriever | format_docs, "company": RunnablePassthrough()}
        | divergence_prompt
        | llm
        | StrOutputParser()
    )

    analysis = divergence_chain.invoke(company)
    print(f"\nAnalysis:\n{analysis}")
    return analysis