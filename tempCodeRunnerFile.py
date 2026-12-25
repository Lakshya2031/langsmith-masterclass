# pip install -U langchain langchain-google-genai langchain-community faiss-cpu pypdf python-dotenv langsmith requests

import os
import requests
import time
from pathlib import Path
from dotenv import load_dotenv

from langsmith import traceable

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

PDF_PATH = str(Path(__file__).resolve().parent / "islr.pdf")


class JinaV5Embeddings(Embeddings):
    api_url = "https://api.jina.ai/v1/embeddings"
    model = "jina-embeddings-v5-text-small"
    batch_size = 32

    def __init__(self, api_key: str):
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {api_key}"})

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        embeddings = []
        for start in range(0, len(texts), self.batch_size):
            payload = {
                "model": self.model,
                "task": task,
                "input": texts[start:start + self.batch_size],
            }
            for attempt in range(3):
                response = self.session.post(
                    self.api_url,
                    json=payload,
                    timeout=60,
                )
                if (
                    response.status_code != 429
                    or "RATE_TOKEN_LIMIT_EXCEEDED" not in response.text
                    or attempt == 2
                ):
                    break
                print("Jina token rate limit reached; retrying in 60 seconds.")
                time.sleep(60)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                details = f" Jina response: {response.text}"
                if retry_after:
                    details += f" Retry after {retry_after} seconds."
                raise requests.HTTPError(
                    f"Jina API rate limit or quota error (HTTP 429).{details}",
                    response=response,
                )
            response.raise_for_status()
            data = response.json()["data"]
            embeddings.extend(
                item["embedding"] for item in sorted(data, key=lambda item: item["index"])
            )
        return embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "retrieval.passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "retrieval.query")[0]

# ----------------- helpers (not traced individually) -----------------
@traceable(name="load_pdf")
def load_pdf(path: str):
    loader = PyPDFLoader(path)
    return loader.load()  # list[Document]

@traceable(name="split_documents")
def split_documents(docs, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)

@traceable(name="build_vectorstore")
def build_vectorstore(splits):
    api_key = os.getenv("JINA_API_KEY")
    if not api_key:
        raise ValueError("Set JINA_API_KEY in your .env file to use Jina embeddings.")
    emb = JinaV5Embeddings(api_key)
    return FAISS.from_documents(splits, emb)

# ----------------- parent setup function (traced) -----------------
@traceable(name="setup_pipeline", tags=["setup"])
def setup_pipeline(pdf_path: str, chunk_size=1000, chunk_overlap=150):
    # ✅ These three steps are “clubbed” under this parent function
    docs = load_pdf(pdf_path)
    splits = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vs = build_vectorstore(splits)
    return vs

# ----------------- model, prompt, and run -----------------
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer ONLY from the provided context. If not found, say you don't know."),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

# ----------------- one top-level (root) run -----------------
@traceable(name="pdf_rag_full_run")
def setup_pipeline_and_query(pdf_path: str, question: str):
    # Parent setup run (child of root)
    vectorstore = setup_pipeline(pdf_path, chunk_size=1000, chunk_overlap=150)

    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    parallel = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })

    chain = parallel | prompt | llm | StrOutputParser()

    # This LangChain run stays under the same root (since we're inside this traced function)
    lc_config = {"run_name": "pdf_rag_query"}
    return chain.invoke(question, config=lc_config)

# ----------------- CLI -----------------
if __name__ == "__main__":
    print("PDF RAG ready. Ask a question (or Ctrl+C to exit).")
    q = input("\nQ: ").strip()
    ans = setup_pipeline_and_query(PDF_PATH, q)
    print("\nA:", ans)
