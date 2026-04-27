from fastapi import FastAPI
from pydantic import BaseModel
from rag import create_chain

app = FastAPI()
qa_chain = create_chain()

class Question(BaseModel):
    query: str

@app.get("/")
def root():
    return {"message": "RAG Service API", "docs": "/docs"}

@app.post("/ask")
def ask(q: Question):
    try:
        response = qa_chain.invoke(q.query)
        return {"answer": str(response).strip()}
    except Exception as e:
        return {"error": str(e), "answer": None}