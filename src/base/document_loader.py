"""
Module quản lý việc tải và xử lý tài liệu PDF
"""
import glob
from typing import List
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .text_processor import clean_vietnamese_text


class SimpleLoader:
    """
    Class để tải tài liệu PDF và làm sạch nội dung
    """
    
    def load_pdf(self, pdf_file: str):
        """
        Tải một file PDF và làm sạch nội dung văn bản
        
        Args:
            pdf_file: Đường dẫn đến file PDF
            
        Returns:
            List các Document đã được làm sạch
        """
        docs = PyPDFLoader(pdf_file, extract_images=True).load()
        
        # Làm sạch nội dung văn bản của mỗi document
        for doc in docs:
            doc.page_content = clean_vietnamese_text(doc.page_content)
            
        return docs
    
    def load_dir(self, dir_path: str) -> List:
        """
        Tải tất cả file PDF trong một thư mục
        
        Args:
            dir_path: Đường dẫn đến thư mục chứa PDF
            
        Returns:
            List tất cả documents từ các file PDF
            
        Raises:
            ValueError: Nếu không tìm thấy file PDF nào
        """
        pdf_files = glob.glob(f"{dir_path}/*.pdf")
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {dir_path}")
        
        all_docs = []
        for pdf_file in tqdm(pdf_files, desc="Loading PDFs"):
            try:
                all_docs.extend(self.load_pdf(pdf_file))
            except Exception as e:
                print(f"Error loading {pdf_file}: {str(e)}")
                
        return all_docs


class TextSplitter:
    """
    Class để chia nhỏ văn bản thành các chunks phù hợp
    """
    
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 120,
    ):
        """
        Khởi tạo Text Splitter
        
        Args:
            chunk_size: Kích thước mỗi chunk (số ký tự)
            chunk_overlap: Số ký tự overlap giữa các chunks
        """
        self.splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", " ", ""],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )
    
    def split(self, documents):
        """
        Chia danh sách documents thành các chunk nhỏ hơn
        
        Args:
            documents: List các Document cần chia
            
        Returns:
            List các chunk documents
        """
        return self.splitter.split_documents(documents)