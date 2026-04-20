import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# Load env
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="Smart RAG Chatbot", page_icon="🤖", layout="wide")

# 🌈 Custom CSS for better UI
st.markdown("""
<style>
.chat-user {
    background-color: #1f77b4;
    padding: 10px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: white;
}
.chat-bot {
    background-color: #2e2e2e;
    padding: 10px;
    border-radius: 10px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("🤖 Smart RAG Chatbot")
st.caption("Upload a document and ask intelligent questions")

if not api_key:
    st.error("Add OPENAI_API_KEY in .env")
    st.stop()

# Session memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    k_value = st.slider("Top-K Retrieval", 1, 10, 4)
    st.info("Higher K = more context, slower response")

# Upload
uploaded_file = st.file_uploader("📂 Upload PDF or TXT", type=["pdf", "txt"])

if uploaded_file:
    file_path = f"temp_{uploaded_file.name}"
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Load
    loader = PyPDFLoader(file_path) if file_path.endswith(".pdf") else TextLoader(file_path)
    docs = loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    # Embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Vector DB
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k_value})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    st.success("✅ Document ready! Ask anything")

    # Input
    query = st.chat_input("Ask your question...")

    if query:
        with st.spinner("🔍 Retrieving and thinking..."):

            retrieved_docs = retriever.invoke(query)

            context = "\n\n".join([doc.page_content for doc in retrieved_docs])

            prompt = f"""
            You are an expert assistant.

            Answer clearly and concisely based on the context.
            If possible, summarize and highlight key insights.

            Context:
            {context}

            Question:
            {query}
            """

            response = llm.invoke(prompt)

            # Save chat
            st.session_state.messages.append(("user", query))
            st.session_state.messages.append(("bot", response.content, retrieved_docs))

# 💬 Display chat
for msg in st.session_state.messages:
    if msg[0] == "user":
        st.markdown(f"<div class='chat-user'>🧑 {msg[1]}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='chat-bot'>🤖 {msg[1]}</div>", unsafe_allow_html=True)

        # 📌 Show retrieved chunks
        with st.expander("📄 View Sources"):
            for i, doc in enumerate(msg[2]):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(doc.page_content[:500] + "...")