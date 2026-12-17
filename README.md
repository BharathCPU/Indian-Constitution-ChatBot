# Indian Constitution RAG

A local-document question-answering app for asking questions about the Indian
Constitution. It retrieves relevant passages from `INDIAN_Constitution.pdf`,
sends those passages and your question to Groq, and displays the generated
answer with PDF page references.

## Features

- Streamlit chat interface for asking follow-up questions.
- PDF text extraction with page metadata.
- Local semantic embeddings using FastEmbed and
  `sentence-transformers/all-MiniLM-L6-v2`.
- Similarity search over Constitution text with Qdrant in memory.
- Groq-powered answers with retrieved page citations.
- No Groq request is made until you submit a question.

## Requirements

- Windows, macOS, or Linux.
- Python 3.10 or later.
- A Groq API key with access to the selected model.
- `INDIAN_Constitution.pdf` in the same folder as `main.py`.

The embedding model is downloaded the first time the app indexes the PDF. It
runs locally after that. The Groq model is accessed over the network.

## Setup on Windows

Open PowerShell in the project folder:

```powershell
cd "C:\path\to\Indian Constitution RAG"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, either allow local scripts for
your user or run the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Configure Groq

Create or update the `.env` file in the project folder:

```dotenv
Groq_API=your_groq_api_key
```

The default model is `openai/gpt-oss-120b`. If that model is unavailable to
your account, specify another model ID enabled for your Groq plan:

```dotenv
GROQ_MODEL=your_available_model_id
```

Keep `.env` private. It is excluded from Git by `.gitignore`; never put an API
key in source code, README content, or a public repository.

## Run the app

From the project folder with the virtual environment activated:

```powershell
streamlit run main.py
```

Open the local address printed by Streamlit, usually
`http://localhost:8501`. Enter a question in the chat box and press Enter. For
example:

- What are the Fundamental Rights?
- What does the Constitution say about freedom of speech?
- How is the President of India elected?

Answers are grounded in retrieved PDF passages and include page citations.
Retrieved passages can be expanded below an answer. Follow-up turns are sent
as conversation context along with passages retrieved for the latest question.

## How it works

1. The app reads the PDF next to `main.py` and extracts its text and page
   numbers.
2. Text is split into chunks of 1,000 characters with 150 characters of
   overlap.
3. FastEmbed creates local embeddings and Qdrant indexes the chunks in memory.
4. For each question, the app retrieves the five most similar chunks.
5. The question, recent chat history, and retrieved passages are sent to the
   configured Groq model.
6. The answer is shown with citations and the retrieved source passages.

The index is cached while the Streamlit process is running. It is rebuilt
after an app restart. Replacing the PDF changes the cache key and causes the
new document to be indexed.

## Privacy and limitations

- Embedding and retrieval run locally. The question, recent conversation
  history, and retrieved PDF passages are sent to Groq to generate an answer.
- This app is for finding information in the supplied document, not legal
  advice. Verify important conclusions against an authoritative source.
- Answers can be incomplete or incorrect. Check the cited pages and retrieved
  passages.
- The PDF needs selectable text. Scanned pages without embedded text require
  OCR, which this app does not currently perform.
- Groq model availability and free-tier quotas can change and depend on your
  account. Configure `GROQ_MODEL` if needed.

## Troubleshooting

### The app says the Groq API key is missing

Check that `.env` is in the project folder, that the variable is spelled
exactly `Groq_API`, and restart Streamlit after editing it.

### Groq returns a model or access error

Set `GROQ_MODEL` to a model ID currently available to your Groq account, then
restart Streamlit. Free-tier models and quotas may change.

### The PDF cannot be found

Place `INDIAN_Constitution.pdf` in the same folder as `main.py`. The filename
must match exactly.

### The first startup is slow

The PDF is being embedded and the embedding model may be downloading. Later
questions reuse the in-memory index until the app process is restarted.
