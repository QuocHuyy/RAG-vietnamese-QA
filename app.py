"""
Gradio Web Interface cho hệ thống RAG
"""
import os
import sys
import gradio as gr

# Thiết lập đường dẫn
PROJECT_ROOT = "/content/rag_langchain"
os.chdir(PROJECT_ROOT)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from main import build_rag_system, answer_question
from src.utils.data_downloader import download_sample_pdfs


# Biến global để lưu rag_chain
rag_chain = None


def initialize_system():
    """
    Khởi tạo hệ thống RAG
    """
    global rag_chain
    
    DATA_DIR = os.path.join(PROJECT_ROOT, "data_source", "generative_ai")
    
    # Tải dữ liệu mẫu
    print("Downloading sample PDFs...")
    download_sample_pdfs(DATA_DIR)
    
    # Xây dựng hệ thống
    rag_chain = build_rag_system(DATA_DIR)
    
    return "✅ Hệ thống đã sẵn sàng!"


def ask_question(question: str) -> str:
    """
    Xử lý câu hỏi từ giao diện
    
    Args:
        question: Câu hỏi từ người dùng
        
    Returns:
        Câu trả lời
    """
    global rag_chain
    
    if rag_chain is None:
        return "⚠️ Vui lòng khởi tạo hệ thống trước!"
    
    if not question.strip():
        return "⚠️ Vui lòng nhập câu hỏi!"
    
    return answer_question(rag_chain, question)


# Xây dựng giao diện Gradio
with gr.Blocks(
    title="RAG Vietnamese QA",
    theme=gr.themes.Soft()
) as demo:
    
    gr.Markdown("# 🤖 RAG - Hệ Thống Hỏi Đáp Tài Liệu Tiếng Việt")
    gr.Markdown("Hệ thống sử dụng Retrieval Augmented Generation để trả lời câu hỏi dựa trên tài liệu PDF")
    
    # Nút khởi tạo hệ thống
    with gr.Row():
        init_btn = gr.Button("🚀 Khởi tạo hệ thống", variant="primary", size="lg")
        status_msg = gr.Textbox(
            label="Trạng thái",
            interactive=False,
            placeholder="Nhấn nút để khởi tạo hệ thống..."
        )
    
    init_btn.click(
        fn=initialize_system,
        inputs=None,
        outputs=status_msg
    )
    
    gr.Markdown("---")
    
    # Giao diện hỏi đáp
    with gr.Row():
        # Cột bên trái: Input câu hỏi
        with gr.Column(scale=1):
            question_input = gr.Textbox(
                label="📝 Câu hỏi",
                placeholder="Ví dụ: Vì sao classification lại không thể chỉ nhìn accuracy để đánh giá?",
                lines=5,
            )
            submit_btn = gr.Button("Gửi câu hỏi", variant="primary")
            
            gr.Markdown("### 💡 Câu hỏi mẫu:")
            gr.Markdown("""
            - Vì sao classification lại không thể chỉ nhìn accuracy để đánh giá?
            - RAG là gì?
            - Chunking trong RAG có ý nghĩa gì?
            - Cross-Encoder khác gì Bi-Encoder?
            """)
        
        # Cột bên phải: Output câu trả lời
        with gr.Column(scale=2):
            answer_output = gr.Textbox(
                label="💬 Câu trả lời",
                lines=10,
                interactive=False
            )
    
    # Kết nối button với hàm xử lý
    submit_btn.click(
        fn=ask_question,
        inputs=question_input,
        outputs=answer_output,
    )
    
    # Enter key cũng trigger submit
    question_input.submit(
        fn=ask_question,
        inputs=question_input,
        outputs=answer_output,
    )
    
    gr.Markdown("---")
    gr.Markdown("🔧 Framework: LangChain + ChromaDB + Qwen")


if __name__ == "__main__":
    demo.launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860
    )