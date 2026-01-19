"""
Module định nghĩa RAG Chain và Output Parser
"""
import re
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


class FocusedAnswerParser(StrOutputParser):
    """
    Parser để làm sạch và rút gọn câu trả lời của LLM
    """
    
    def parse(self, text: str) -> str:
        """
        Phân tích và làm sạch output từ LLM
        
        Args:
            text: Câu trả lời thô từ LLM
            
        Returns:
            Câu trả lời đã được làm sạch và rút gọn
        """
        text = text.strip()
        
        # Tách phần trả lời nếu có tag [TRẢ LỜI]
        if "[TRẢ LỜI]:" in text:
            answer = text.split("[TRẢ LỜI]:")[-1].strip()
        else:
            answer = text
        
        # Loại bỏ các ký tự đầu dòng không cần thiết
        answer = re.sub(r'^\s*[-\*]\s*', '', answer, flags=re.MULTILINE)
        
        # Gộp các dòng thành một đoạn văn
        answer = re.sub(r'\n+', ' ', answer)
        
        # Lấy tối đa 5 câu đầu tiên và loại bỏ câu quá ngắn
        lines = [
            line.strip() 
            for line in answer.split('. ') 
            if line.strip() and len(line.strip()) > 5
        ]
        
        return '. '.join(lines[:5]) + ('.' if lines else '')


class OfflineRAG:
    """
    Class quản lý RAG Chain cho hệ thống QA offline
    """
    
    def __init__(self, llm):
        """
        Khởi tạo RAG Chain
        
        Args:
            llm: LangChain LLM instance
        """
        self.llm = llm
        
        # Định nghĩa prompt template
        self.prompt = PromptTemplate.from_template("""
Bạn là trợ lý AI phân tích tài liệu tiếng Việt.

[TÀI LIỆU]:
{context}

[CÂU HỎI]:
{question}

Hãy trả lời dựa trên tài liệu. Nếu tài liệu không có thông tin, nói rõ "Không có thông tin".
Trả lời đầy đủ thông tin (3-5 câu chi tiết), không thêm bất kỳ chi tiết nào ngoài tài liệu.

[TRẢ LỜI]:""")
        
        # Khởi tạo answer parser
        self.answer_parser = FocusedAnswerParser()
    
    def get_chain(self, retriever):
        """
        Xây dựng RAG chain từ retriever
        
        Args:
            retriever: LangChain Retriever instance
            
        Returns:
            Runnable RAG chain
        """
        def format_docs(docs):
            """
            Format và loại bỏ documents trùng lặp
            
            Args:
                docs: List documents từ retriever
                
            Returns:
                Chuỗi văn bản đã được format
            """
            formatted = []
            seen = set()
            
            for doc in docs:
                content = doc.page_content.strip()
                
                # Chỉ lấy content có độ dài hợp lý và chưa xuất hiện
                if content and len(content) > 40 and content not in seen:
                    formatted.append(content)
                    seen.add(content)
            
            return "\n\n".join(formatted)
        
        # Xây dựng RAG chain
        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | self.answer_parser
        )
        
        return rag_chain