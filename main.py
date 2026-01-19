"""
Main application - Khởi chạy hệ thống RAG QA
"""
import os
import sys

# Thiết lập đường dẫn
# PROJECT_ROOT = "/content/rag_langchain"
PROJECT_ROOT = "/Users/quochuyy/Desktop/RAG_langchain"

os.chdir(PROJECT_ROOT)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Import các module
from src.base.document_loader import SimpleLoader, TextSplitter
from src.base.vector_database import VectorDB
from src.base.llm_manager import get_hf_llm
from src.rag.rag_chain import OfflineRAG
from src.utils.data_downloader import download_sample_pdfs


def build_rag_system(data_dir: str, persist_dir: str = "/content/chroma_data"):
    """
    Xây dựng hệ thống RAG hoàn chỉnh
    
    Args:
        data_dir: Thư mục chứa PDF
        persist_dir: Thư mục lưu vector database
        
    Returns:
        rag_chain: RAG chain để trả lời câu hỏi
    """
    print("=" * 60)
    print("KHỞI TẠO HỆ THỐNG RAG")
    print("=" * 60)
    
    # 1. Load và xử lý documents
    print("\n[1/5] Loading và xử lý documents...")
    loader = SimpleLoader()
    text_splitter = TextSplitter(chunk_size=400, chunk_overlap=120)
    
    raw_docs = loader.load_dir(data_dir)
    print(f"   ✓ Loaded {len(raw_docs)} documents")
    
    split_docs = text_splitter.split(raw_docs)
    print(f"   ✓ Split into {len(split_docs)} chunks")
    
    # 2. Xây dựng Vector Database
    print("\n[2/5] Xây dựng Vector Database...")
    vdb = VectorDB(
        documents=split_docs,
        persist_dir=persist_dir
    )
    print("   ✓ Vector Database created")
    
    # 3. Tạo Retriever
    print("\n[3/5] Tạo Retriever...")
    retriever = vdb.get_retriever(search_kwargs={"k": 4})
    print("   ✓ Retriever ready")
    
    # 4. Khởi tạo LLM
    print("\n[4/5] Khởi tạo LLM...")
    llm = get_hf_llm()
    print("   ✓ LLM loaded")
    
    # 5. Tạo RAG Chain
    print("\n[5/5] Tạo RAG Chain...")
    rag = OfflineRAG(llm)
    rag_chain = rag.get_chain(retriever)
    print("   ✓ RAG Chain ready")
    
    print("\n" + "=" * 60)
    print("HỆ THỐNG RAG ĐÃ SẴN SÀNG!")
    print("=" * 60 + "\n")
    
    return rag_chain


def answer_question(rag_chain, question: str) -> str:
    """
    Trả lời câu hỏi sử dụng RAG chain
    
    Args:
        rag_chain: RAG chain instance
        question: Câu hỏi từ người dùng
        
    Returns:
        Câu trả lời
    """
    try:
        return rag_chain.invoke(question)
    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    # Cấu hình
    DATA_DIR = os.path.join(PROJECT_ROOT, "data_source", "generative_ai")
    
    # Tải dữ liệu mẫu
    print("Downloading sample PDFs...")
    download_sample_pdfs(DATA_DIR)
    
    # Xây dựng hệ thống
    rag_chain = build_rag_system(DATA_DIR)
    
    # Test với một câu hỏi mẫu
    test_question = "Vì sao classification lại không thể chỉ nhìn accuracy để đánh giá?"
    print(f"\n📝 Câu hỏi: {test_question}")
    print(f"\n💡 Trả lời: {answer_question(rag_chain, test_question)}")