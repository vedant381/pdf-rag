import gradio as gr
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import create_retrieval_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance
from langchain_qdrant import QdrantVectorStore
import os


# -------------------------------------------------
# Globals
# -------------------------------------------------
console = Console()
qa_chain = None
COLLECTION_NAME = "docs"
EMBED_DIM = 768  # dimension for "nomic-embed-text"
qdrant_host = os.getenv("QDRANT_HOST", "localhost")
qdrant_grpc_port = int(os.getenv("QDRANT_GRPC_PORT", 6334))


# -------------------------------------------------
# Utils: Create Retriever
# -------------------------------------------------
def create_retriever(chunks):
    """Create retriever backed by Qdrant"""
    console.print("[bold magenta]⚙️ Generating embeddings and storing in Qdrant ...")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Connect to Qdrant (gRPC)
    qdrant_client = QdrantClient(
    host=qdrant_host,
    port=qdrant_grpc_port,
    prefer_grpc=True
    )
    # Recreate collection fresh each time
    qdrant_client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE)
    )

    # Store chunks in Qdrant
    vectorstore = QdrantVectorStore(
        client=qdrant_client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )
    vectorstore.add_documents(chunks)

    return vectorstore.as_retriever()


# -------------------------------------------------
# Step 1: Load and Process PDFs
# -------------------------------------------------
def load_pdfs(files):
    global qa_chain
    console.rule("[bold green]📥 Loading and Processing PDFs")

    # Load all PDFs into documents
    raw_docs = []
    for file in files:
        pdf_path = Path(file.name)
        console.print(Panel.fit(f"Processing: [cyan]{pdf_path}[/cyan]"))
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        console.print(f"🔹 Loaded {len(docs)} pages from {pdf_path}")
        raw_docs.extend(docs)

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(raw_docs)
    console.print(f"[bold yellow]📑 Total Chunks Created: {len(chunks)}[/bold yellow]")
    console.print(Pretty(chunks[:2]))

    # Build retriever
    retriever = create_retriever(chunks)

    # Prompt template
    system_prompt = (
        "Use the given context to answer the question. "
        "If you don't know the answer, say you don't know. "
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "{input}")
    ])

    # Chain with LLM
    llm = ChatOllama(model="llama3.2")
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    qa_chain = create_retrieval_chain(retriever, question_answer_chain)

    console.print("[bold green]✅ PDF(s) uploaded, indexed, and ready![/bold green]")
    return "✅ PDF(s) uploaded and indexed!"


# -------------------------------------------------
# Step 2: Ask Questions
# -------------------------------------------------
def ask_question(query, history):
    console.rule("[bold blue]💬 New Query")
    console.print(f"[cyan]User Question:[/cyan] {query}")

    if qa_chain is None:
        msg = "⚠️ Please upload PDFs first."
        console.print(f"[red]{msg}[/red]")
        return history + [[query, msg]]

    result = qa_chain.invoke({"input": query}).get("answer")
    console.print(Panel.fit(f"[bold green]Answer:[/bold green]\n{result}"))

    return history + [[query, result]]


# -------------------------------------------------
# Step 3: Gradio UI
# -------------------------------------------------
with gr.Blocks(theme="default") as demo:
    gr.Markdown("## 📄 Chat with Your PDFs (Ollama + LangChain + Qdrant)")

    with gr.Tab("Upload PDFs"):
        file_uploader = gr.File(file_types=[".pdf"], file_count="multiple", label="📤 Upload PDF files")
        upload_btn = gr.Button("🚀 Upload & Process")
        status = gr.Textbox(label="Status")
        upload_btn.click(load_pdfs, inputs=[file_uploader], outputs=status)

    with gr.Tab("Chat"):
        chatbot = gr.Chatbot(label="🤖 PDF Assistant")
        query = gr.Textbox(label="Ask me something from your PDFs")
        ask_btn = gr.Button("🔍 Ask")
        ask_btn.click(ask_question, inputs=[query, chatbot], outputs=[chatbot])

demo.launch()
