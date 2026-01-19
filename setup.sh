#!/bin/bash

# Script thiết lập môi trường và cấu trúc dự án RAG

echo "=========================================="
echo "THIẾT LẬP DỰ ÁN RAG LANGCHAIN"
echo "=========================================="

# Thiết lập biến môi trường
# export PROJECT_ROOT="/content/rag_langchain"
export PROJECT_ROOT="/Users/quochuyy/Desktop/RAG_langchain"
export TOKENIZERS_PARALLELISM="false"

echo -e "\n[1/4] Tạo cấu trúc thư mục..."

# Tạo các thư mục cần thiết
mkdir -p $PROJECT_ROOT/data_source/generative_ai
mkdir -p $PROJECT_ROOT/src/base
mkdir -p $PROJECT_ROOT/src/rag
mkdir -p $PROJECT_ROOT/src/utils

echo "✓ Thư mục đã được tạo"

echo -e "\n[2/4] Tạo __init__.py files..."

# Tạo các file __init__.py
touch $PROJECT_ROOT/src/__init__.py
touch $PROJECT_ROOT/src/base/__init__.py
touch $PROJECT_ROOT/src/rag/__init__.py
touch $PROJECT_ROOT/src/utils/__init__.py

echo "✓ __init__.py files đã được tạo"

echo -e "\n[3/4] Cài đặt dependencies..."

# Cài đặt các thư viện từ requirements.txt
pip install -q -r requirements.txt

echo "✓ Dependencies đã được cài đặt"

echo -e "\n[4/4] Thiết lập HuggingFace token..."

# Lưu ý về token (người dùng cần thay thế)
echo "⚠️  QUAN TRỌNG: Bạn cần thiết lập HuggingFace token"
echo "   Chỉnh sửa file .env và thêm: HF_TOKEN=your_token_here"

echo -e "\n=========================================="
echo "THIẾT LẬP HOÀN TẤT!"
echo "=========================================="
echo -e "\nCấu trúc dự án:"
echo "$PROJECT_ROOT/"
echo "├── data_source/"
echo "│   └── generative_ai/    # Chứa PDF files"
echo "├── src/"
echo "│   ├── base/"
echo "│   │   ├── text_processor.py"
echo "│   │   ├── document_loader.py"
echo "│   │   ├── vector_database.py"
echo "│   │   └── llm_manager.py"
echo "│   ├── rag/"
echo "│   │   └── rag_chain.py"
echo "│   └── utils/"
echo "│       └── data_downloader.py"
echo "├── main.py"
echo "├── app.py"
echo "├── requirements.txt"
echo "└── setup.sh"
echo -e "\nSử dụng:"
echo "  - Chạy console: python main.py"
echo "  - Chạy web UI: python app.py"