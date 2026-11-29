# 🏃 Health & Running Coach Chatbot (RAG)

A specialized Retrieval-Augmented Generation (RAG) virtual assistant for running health and training. The chatbot answers questions on training plans (building an aerobic base, improving pace/cadence, 10km–21km race goals), injury recovery, and sports nutrition—grounded in a curated PDF knowledge base with source citations to minimize LLM hallucinations.

🌐 **Live Demo:** [runforbeginners.streamlit.app](https://runforbeginners.streamlit.app)

---

## ✨ Key Features
- **Grounded Responses & Citations:** Answers strictly based on the provided PDF knowledge base and cites sources as `(filename:page)`.
- **Fast Local Retrieval:** Uses HuggingFace embeddings (`sentence-transformers/all-MiniLM-L6-v2`) with **FAISS** (Cosine similarity) for fast semantic search.
- **High-Speed Inference:** Powered by **Groq API** with real-time streaming responses.
- **Interactive Web UI:** Built with **Streamlit** for a clean chat experience.

---

## 🛠️ Tech Stack
- **Language:** Python
- **Framework:** LangChain (LCEL)
- **Vector Database:** FAISS (`faiss-cpu`)
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM Provider:** Groq API
- **Frontend:** Streamlit

---

## 📂 Project Structure
```text
running-coach-rag/
├── data/               # Curated PDF documents (training plans, nutrition, injury recovery)
├── faiss_index/        # Saved FAISS vector store
├── ingest.py           # Document loading, chunking, and vector indexing pipeline
├── app.py              # Streamlit web application & RAG chain
├── requirements.txt    # Python dependencies
└── .env                # Environment variables (not committed)