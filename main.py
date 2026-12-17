import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from fastembed import TextEmbedding
from groq import Groq, GroqError
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_PATH = Path(__file__).with_name("INDIAN_Constitution.pdf")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
RETRIEVAL_COUNT = 5

SYSTEM_PROMPT = """You answer questions using only the supplied Indian Constitution excerpts.
If the excerpts do not contain enough information, say so instead of guessing.
Cite supporting pages using the format [PDF p. N]. Distinguish the text of the
Constitution from interpretation, and do not present your response as legal advice."""


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str) -> None:
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(self.model.query_embed(text)).tolist()


@st.cache_resource(show_spinner="Reading and indexing the Constitution PDF...")
def load_vector_store(pdf_path: str, pdf_signature: tuple[int, int]) -> QdrantVectorStore:
    path = Path(pdf_path)
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != pdf_signature:
        raise RuntimeError("The PDF changed while it was being loaded. Restart the app and try again.")

    documents = PyMuPDFLoader(str(path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError(f"No readable text was found in {path.name}.")

    embeddings = LocalEmbeddings(model_name=EMBEDDING_MODEL)
    return QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        location=":memory:",
        collection_name="indian_constitution",
    )


def create_answer(
    client: Groq,
    model: str,
    question: str,
    history: list[dict[str, object]],
    vector_store: QdrantVectorStore,
) -> tuple[str, list[tuple[int, str]]]:
    matches = vector_store.similarity_search(question, k=RETRIEVAL_COUNT)
    if not matches:
        return "I couldn't find relevant text in the Constitution PDF.", []

    context_parts: list[str] = []
    sources: dict[int, str] = {}
    for document in matches:
        page_number = int(document.metadata["page"]) + 1
        content = document.page_content.strip()
        context_parts.append(f"[PDF p. {page_number}]\n{content}")
        sources.setdefault(page_number, content)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for previous_message in history[-6:]:
        role = previous_message["role"]
        content = previous_message["content"]
        if not isinstance(content, str):
            raise TypeError("Conversation message content must be text.")
        if role == "user":
            messages.append({"role": "user", "content": content})
        elif role == "assistant":
            messages.append({"role": "assistant", "content": content})
        else:
            raise ValueError(f"Unsupported conversation role: {role!r}")
    messages.append(
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                "Relevant excerpts from the Indian Constitution PDF:\n"
                + "\n\n".join(context_parts)
            ),
        }
    )
    response = client.chat.completions.create(model=model, messages=messages)
    answer = response.choices[0].message.content if response.choices else None
    if not answer:
        raise RuntimeError("Groq returned an empty answer.")
    cited_pages = ", ".join(f"[PDF p. {page}]" for page in sorted(sources))
    answer = f"{answer.rstrip()}\n\nSources: {cited_pages}"
    return answer, sorted(sources.items())


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="Indian Constitution RAG", page_icon="📜")
    st.title("Ask the Indian Constitution")
    st.caption("Answers are grounded in the local PDF and include page references.")

    with st.sidebar:
        st.subheader("Configuration")
        st.write(f"Model: `{os.getenv('GROQ_MODEL', DEFAULT_GROQ_MODEL)}`")
        if not os.getenv("Groq_API"):
            st.warning("Set `Groq_API` in a `.env` file to enable answers.")
        st.caption("The embedding model runs locally; Groq is used only to generate answers.")

    if not PDF_PATH.is_file():
        st.error(f"Constitution PDF not found: {PDF_PATH}")
        st.stop()

    pdf_stat = PDF_PATH.stat()
    vector_store = load_vector_store(
        str(PDF_PATH),
        (pdf_stat.st_size, pdf_stat.st_mtime_ns),
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("Retrieved PDF passages"):
                    for page_number, excerpt in message["sources"]:
                        st.markdown(f"**PDF p. {page_number}**")
                        st.write(excerpt[:700] + ("..." if len(excerpt) > 700 else ""))

    question = st.chat_input("Ask a question about the Constitution")
    if not question:
        return

    api_key = os.getenv("Groq_API")
    if not api_key:
        st.error("Groq API key is missing. Add `Groq_API=your_key` to the `.env` file.")
        return

    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        st.markdown(question)

    client = Groq(api_key=api_key)
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    history = st.session_state.messages[:-1]
    try:
        answer, sources = create_answer(client, model, question, history, vector_store)
    except GroqError as exc:
        st.error(f"Groq request failed: {exc}")
        return

    assistant_message = {
        "role": "assistant",
        "content": answer,
        "sources": sources,
    }
    st.session_state.messages.append(assistant_message)
    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            with st.expander("Retrieved PDF passages"):
                for page_number, excerpt in sources:
                    st.markdown(f"**PDF p. {page_number}**")
                    st.write(excerpt[:700] + ("..." if len(excerpt) > 700 else ""))


if __name__ == "__main__":
    main()
