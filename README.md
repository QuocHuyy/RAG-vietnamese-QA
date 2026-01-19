# RAG Question Answering System

Hệ thống hỏi đáp dựa trên tài liệu PDF tiếng Việt sử dụng Retrieval Augmented Generation (RAG).

## 📋 Tổng quan

Dự án này xây dựng một hệ thống QA (Question Answering) hoàn chỉnh cho tài liệu tiếng Việt, kết hợp:

- **LangChain**: Framework để xây dựng ứng dụng LLM
- **ChromaDB**: Vector database để lưu trữ và tìm kiếm
- **Qwen 2.5**: Mô hình ngôn ngữ để sinh câu trả lời
- **Gradio**: Giao diện web tương tác

## 🏗️ Kiến trúc hệ thống

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   PDF Docs  │────▶│   Chunking   │────▶│  Embedding  │
└─────────────┘     └──────────────┘     └─────────────┘
                                                │
                                                ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│   Answer    │◀────│     LLM      │◀────│  ChromaDB   │
└─────────────┘     └──────────────┘     └─────────────┘
                           ▲
                           │
                    ┌──────────────┐
                    │ User Query   │
                    └──────────────┘
```

## 📁 Cấu trúc dự án

```
rag_langchain/
├── data_source/
│   └── generative_ai/          # Thư mục chứa PDF files
├── src/
│   ├── base/
│   │   ├── __init__.py
│   │   ├── text_processor.py   # Xử lý và làm sạch văn bản
│   │   ├── document_loader.py  # Load và split documents
│   │   ├── vector_database.py  # Quản lý ChromaDB
│   │   └── llm_manager.py      # Khởi tạo LLM
│   ├── rag/
│   │   ├── __init__.py
│   │   └── rag_chain.py        # RAG chain và parser
│   └── utils/
│       ├── __init__.py
│       └── data_downloader.py  # Tải dữ liệu mẫu
├── main.py                      # Console application
├── app.py                       # Gradio web interface
├── requirements.txt
├── setup.sh
└── README.md
```

## 🚀 Cài đặt

### Bước 1: Clone repository

```bash
git clone <repository-url>
cd rag_langchain
```

### Bước 2: Thiết lập môi trường

```bash
# Chạy script setup
bash setup.sh

# Hoặc cài đặt thủ công
pip install -r requirements.txt
```

### Bước 3: Cấu hình HuggingFace Token

Để sử dụng các mô hình từ HuggingFace, bạn cần:

1. Tạo token tại: https://huggingface.co/settings/tokens
2. Thiết lập biến môi trường:

```bash
export HF_TOKEN="your_token_here"
```

Hoặc trong Python:

```python
import os
os.environ["HF_TOKEN"] = "your_token_here"
```

## 💻 Sử dụng

### Chạy console application

```bash
python main.py
```

### Chạy web interface

```bash
python app.py
```

Sau đó mở trình duyệt tại: http://localhost:7860

## 📝 API Usage

### Sử dụng trong code

```python
from main import build_rag_system, answer_question

# Khởi tạo hệ thống
data_dir = "/path/to/pdf/folder"
rag_chain = build_rag_system(data_dir)

# Đặt câu hỏi
question = "RAG là gì?"
answer = answer_question(rag_chain, question)
print(answer)
```

### Sử dụng từng component

```python
from src.base.document_loader import SimpleLoader, TextSplitter
from src.base.vector_database import VectorDB
from src.base.llm_manager import get_hf_llm
from src.rag.rag_chain import OfflineRAG

# 1. Load documents
loader = SimpleLoader()
docs = loader.load_dir("data_source/generative_ai")

# 2. Split documents
splitter = TextSplitter(chunk_size=400, chunk_overlap=120)
chunks = splitter.split(docs)

# 3. Tạo vector database
vdb = VectorDB(documents=chunks)
retriever = vdb.get_retriever(search_kwargs={"k": 4})

# 4. Khởi tạo LLM
llm = get_hf_llm()

# 5. Tạo RAG chain
rag = OfflineRAG(llm)
rag_chain = rag.get_chain(retriever)

# 6. Trả lời câu hỏi
answer = rag_chain.invoke("Câu hỏi của bạn?")
```

## ⚙️ Cấu hình

### Tùy chỉnh Text Splitter

```python
splitter = TextSplitter(
    chunk_size=500,      # Kích thước chunk (ký tự)
    chunk_overlap=150    # Số ký tự overlap
)
```

### Tùy chỉnh Retriever

```python
retriever = vdb.get_retriever(
    search_kwargs={
        "k": 5  # Số lượng documents trả về
    }
)
```

### Tùy chỉnh LLM

```python
llm = get_hf_llm(
    model_name="Qwen/Qwen2.5-3B-Instruct",
    temperature=0.2,      # Độ sáng tạo (0.0-1.0)
    max_new_tokens=450    # Độ dài câu trả lời
)
```

## 🔧 Troubleshooting

### Lỗi GPU/CUDA

Nếu gặp lỗi về GPU, thêm vào code:

```python
import torch
torch.cuda.empty_cache()
```

### Lỗi Embedding Model

Nếu model embedding không tải được, thử:

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
```

### Lỗi ChromaDB

Xóa thư mục database cũ:

```bash
rm -rf /content/chroma_data
```

## 📚 Tài liệu tham khảo

- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Qwen Model](https://huggingface.co/Qwen)
- [Tutorial gốc](https://aivietnam.edu.vn)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.
