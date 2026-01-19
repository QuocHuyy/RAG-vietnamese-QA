"""
Module quản lý Large Language Models
"""
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from langchain_huggingface import HuggingFacePipeline


def get_hf_llm(
    model_name: str = "Qwen/Qwen2.5-3B-Instruct",
    temperature: float = 0.2,
    max_new_tokens: int = 450,
    **kwargs
):
    """
    Khởi tạo LLM từ HuggingFace và đóng gói thành LangChain pipeline
    
    Args:
        model_name: Tên model từ HuggingFace Hub
        temperature: Độ sáng tạo của model (0.0 - 1.0)
        max_new_tokens: Số token tối đa để sinh
        **kwargs: Các tham số bổ sung cho model
        
    Returns:
        LangChain HuggingFacePipeline instance
    """
    # Load model với cấu hình tối ưu
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Tạo text generation pipeline
    model_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True,
        top_p=0.75
    )
    
    # Đóng gói pipeline thành LangChain LLM
    llm = HuggingFacePipeline(
        pipeline=model_pipeline,
        model_kwargs=kwargs
    )
    
    return llm