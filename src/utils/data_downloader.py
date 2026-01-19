"""
Module quản lý việc tải dữ liệu PDF
"""
import os
import wget


def download_sample_pdfs(data_dir: str):
    """
    Tải các file PDF mẫu về thư mục chỉ định
    
    Args:
        data_dir: Đường dẫn thư mục lưu PDF
    """
    os.makedirs(data_dir, exist_ok=True)
    
    # Danh sách các tài liệu PDF mẫu
    pdf_links = [
        {
            "title": "Vòng lặp for và ứng dụng",
            "url": "https://docs.google.com/uc?export=download&id=1_zJnj5qORwzMH6vgftGzkYu4fFew6Pq4"
        },
        {
            "title": "Giám sát hệ thống AI với Grafana và Prometheus",
            "url": "https://docs.google.com/uc?export=download&id=1gZWLJddiuLdZZ8j_Nmfu_r7fISGRW6J"
        },
        {
            "title": "Các Thước Đo Đánh Giá Mô Hình Hồi Quy",
            "url": "https://docs.google.com/uc?export=download&id=1Cf9pNW0mkMxaakDcpliN3isTVqRQtR3"
        },
        {
            "title": "A simple, strong baseline for Long-Term Forecasts",
            "url": "https://docs.google.com/uc?export=download&id=16KFeWi0ONqV3ZJYAgC_20y7bxUNGd9hU"
        },
    ]
    
    # Tải các file PDF về thư mục dữ liệu nếu chưa tồn tại
    for pdf_info in pdf_links:
        save_path = os.path.join(data_dir, f"{pdf_info['title']}.pdf")
        
        if not os.path.exists(save_path):
            try:
                print(f"Downloading: {pdf_info['title']}...")
                wget.download(pdf_info["url"], out=save_path)
                print(f"\n✓ Downloaded: {pdf_info['title']}")
            except Exception as e:
                print(f"\n✗ Error downloading {pdf_info['title']}: {str(e)}")
        else:
            print(f"✓ Already exists: {pdf_info['title']}")