"""
Module quản lý Vector Database sử dụng ChromaDB
"""
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


class VectorDB:
    """
    Class quản lý Vector Database cho hệ thống RAG
    """
    
    def __init__(
        self,
        documents=None,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        collection_name: str = "vietnamese_docs",
        persist_dir: str = "/content/chroma_data",
    ):
        """
        Khởi tạo Vector Database
        
        Args:
            documents: List documents để index (None nếu load từ disk)
            embedding_model: Tên model embedding từ HuggingFace
            collection_name: Tên collection trong ChromaDB
            persist_dir: Thư mục lưu trữ database
        """
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        
        # Khởi tạo embedding model
        self.embedding = HuggingFaceEmbeddings(model_name=embedding_model)
        
        # Xây dựng hoặc tải database
        self.db = self._build_db(documents)
    
    def _build_db(self, documents):
        """
        Xây dựng hoặc tải Vector Database
        
        Args:
            documents: List documents để index
            
        Returns:
            ChromaDB instance
        """
        # Trường hợp tải database đã có từ persist_dir
        if documents is None or len(documents) == 0:
            db = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embedding,
                persist_directory=self.persist_dir,
            )
        # Trường hợp tạo mới database từ documents
        else:
            db = Chroma.from_documents(
                documents=documents,
                embedding=self.embedding,
                collection_name=self.collection_name,
                persist_directory=self.persist_dir,
            )
        
        return db
    
    def get_retriever(self, search_kwargs: dict = None):
        """
        Tạo retriever để tìm kiếm tương đồng
        
        Args:
            search_kwargs: Tham số tìm kiếm (vd: {"k": 4})
            
        Returns:
            Retriever instance
        """
        if search_kwargs is None:
            search_kwargs = {"k": 4}  # Mặc định lấy 4 document gần nhất
        
        return self.db.as_retriever(
            search_type="similarity",
            search_kwargs=search_kwargs,
        )