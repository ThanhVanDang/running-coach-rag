import os
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

DATA_PATH = "./data"
DB_FAISS_PATH = "./faiss_index"

# Các tham số RAG có thể tinh chỉnh
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def build_vector_db():
    print("1. Đang đọc tài liệu PDF từ thư mục ./data ...")
    loader = DirectoryLoader(
        path=DATA_PATH,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True
    )
    docs = loader.load()
    if not docs:
        print("Lỗi: Không tìm thấy file PDF nào trong thư mục ./data!")
        return

    print(f"2. Đang cắt nhỏ {len(docs)} trang tài liệu...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True
    )
    splits = text_splitter.split_documents(docs)

    print("3. Đang tạo Vector Embeddings và lưu vào FAISS...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(
        documents=splits,
        embedding=embeddings,
        distance_strategy=DistanceStrategy.COSINE
    )

    vectorstore.save_local(DB_FAISS_PATH)
    print(f"Hoàn tất! Đã lưu {len(splits)} đoạn văn bản vào '{DB_FAISS_PATH}'.")

if __name__ == "__main__":
    build_vector_db()