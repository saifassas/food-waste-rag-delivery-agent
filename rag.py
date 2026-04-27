from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama

import os
from pathlib import Path

def create_chain():
    data_dir = Path("data")
    documents = []

    # 🔹 Load all txt files
    for txt_file in data_dir.glob("*.txt"):
        loader = TextLoader(str(txt_file))
        documents.extend(loader.load())

    # 🔹 Embeddings (fast)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 🔥 FAISS persistence (VERY IMPORTANT)
    if os.path.exists("faiss_index"):
        db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    else:
        db = FAISS.from_documents(documents, embeddings)
        db.save_local("faiss_index")

    # ⚡ Reduce retrieved docs for speed
    retriever = db.as_retriever(search_kwargs={"k": 2})

    # 🔥 Faster model (change from mistral)
    llm = Ollama(
        model="phi3",   # 🔥 much faster than mistral
        temperature=0.3,
        num_predict=100
    )

    # 🧠 Better prompt (short + Tunisian)
    template = """
You are a delivery assistant in Tunisia.

Instructions:
- Be short and clear
- Give steps if needed

Context:
{context}

Question:
{question}
"""

    prompt = ChatPromptTemplate.from_template(template)

    # 🔗 RAG Chain
    qa_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return qa_chain