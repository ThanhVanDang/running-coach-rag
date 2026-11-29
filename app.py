import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
DB_FAISS_PATH = "./faiss_index"
TOP_K = 4

st.set_page_config(page_title="Health & Running Coach AI", page_icon="🏃")
st.title("🏃 Health & Running Coach Chatbot (RAG)")
st.caption("Trợ lý ảo về giáo án chạy bộ, phục hồi chấn thương & dinh dưỡng thể thao (có trích dẫn nguồn).")

@st.cache_resource
def load_rag_chain():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("Chưa tìm thấy GROQ_API_KEY trong file .env!")
        st.stop()

    # Tự động chọn model Groq đang hoạt động
    client = Groq(api_key=api_key)
    models = [m.id for m in client.models.list().data]
    excluded = ("whisper", "guard", "tts", "audio", "embed", "rerank", "playai", "distil")
    chat_models = [m for m in models if not any(ex in m.lower() for ex in excluded)]
    model_name = chat_models[0]
    for pref in ("llama", "qwen", "gemma", "deepseek"):
        for m in chat_models:
            if pref in m.lower():
                model_name = m
                break
        else:
            continue
        break

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    def format_docs_with_citations(docs):
        formatted = []
        for doc in docs:
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", 0) + 1
            formatted.append(f"\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)

    template = (
        "You are a specialized Health & Running Coach AI assistant. "
        "You help runners with training plans (aerobic base, pace/cadence, 10km-21km race goals), "
        "injury recovery, and sports nutrition.\n"
        "STRICT RULES:\n"
        "1) Use ONLY the provided context to answer. Do NOT hallucinate or use outside knowledge.\n"
        "2) If the answer is not in the context, state clearly: 'Mình không tìm thấy thông tin này trong bộ tài liệu hiện có.'\n"
        "3) Always cite your sources at the end of relevant points using the format (filename:page).\n"
        "4) Respond in the same language as the user's question (Vietnamese or English).\n\n"
        "Context:\n{context}\n\n"
        "Question: {question}\n"
        "Answer:"
    )
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatGroq(model=model_name, temperature=0)

    rag_chain = (
        {"context": retriever | format_docs_with_citations, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, model_name

# Khởi tạo RAG Chain
if not os.path.exists(DB_FAISS_PATH):
    st.warning("Chưa có dữ liệu Vector Database. Hãy chạy lệnh `python ingest.py` trong Terminal trước!")
    st.stop()

rag_chain, active_model = load_rag_chain()
st.sidebar.success(f"Model đang chạy:\n`{active_model}`")

# Lưu lịch sử chat
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Ô nhập câu hỏi
if user_input := st.chat_input("Hỏi về giáo án chạy bộ, dinh dưỡng, chấn thương..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        response = st.write_stream(rag_chain.stream(user_input))

    st.session_state.messages.append({"role": "assistant", "content": response})