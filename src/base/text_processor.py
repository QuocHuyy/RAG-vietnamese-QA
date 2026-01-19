"""
Module xử lý văn bản tiếng Việt cho hệ thống RAG
"""
import re
import unicodedata
from typing import List


def clean_vietnamese_text(text: str) -> str:
    """
    Làm sạch và chuẩn hóa văn bản tiếng Việt
    
    Args:
        text: Văn bản đầu vào cần xử lý
        
    Returns:
        Văn bản đã được làm sạch và chuẩn hóa
    """
    # Chuẩn hóa Unicode về dạng NFC cho tiếng Việt
    text = unicodedata.normalize('NFC', text)
    
    # Loại bỏ các ký tự điều khiển nhưng giữ lại \n và \t
    text = "".join(
        char for char in text
        if not unicodedata.category(char).startswith('C') or char in '\n\t'
    )
    
    # Gộp khoảng trắng thừa và dòng trống
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n\s*\n', '\n', text)
    
    return text.strip()