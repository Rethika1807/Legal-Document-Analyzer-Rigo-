from __future__ import annotations

from dataclasses import dataclass
import os
import gc
from typing import Optional, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, GenerationConfig


GRANITE_MODEL_ID = "ibm-granite/granite-3.0-2b-instruct"


@dataclass
class InferenceSettings:
    max_input_tokens: int = 2000  # Reduced for faster processing
    max_new_tokens: int = 300     # Reduced for faster generation
    temperature: float = 0.1      # Lower temperature for more deterministic, faster generation
    top_p: float = 0.9           # Slightly reduced for faster sampling
    top_k: int = 40              # Reduced for faster sampling
    repetition_penalty: float = 1.02  # Reduced for faster generation
    do_sample: bool = False      # Disable sampling for faster generation


class GraniteInference:
    def __init__(self, model_id: str = GRANITE_MODEL_ID, device: Optional[str] = None, token: Optional[str] = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Resolve Hugging Face token (required for gated/private models)
        self.token = token or os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")

        # Optimize model loading with better memory management
        torch.backends.cudnn.benchmark = True if self.device == "cuda" else False
        
        # Load tokenizer with optimizations
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            use_fast=True,  # Use fast tokenizer for better performance
            trust_remote_code=True,
            token=self.token,
        )
        
        # Load model with optimizations
        config = AutoConfig.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            token=self.token,
        )
        
        # Use more efficient loading options with quantization
        load_kwargs = {
            "config": config,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "token": self.token,
        }
        
        # Add quantization for faster inference
        if self.device == "cuda":
            load_kwargs.update({
                "torch_dtype": torch.float16,
                "device_map": "auto",
                "load_in_8bit": True,  # 8-bit quantization for faster inference
            })
        else:
            load_kwargs.update({
                "torch_dtype": torch.float32,
            })
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            **load_kwargs
        )
        
        # Only move to device if not using device_map
        if self.device != "cuda" or "auto" not in str(self.model.device):
            self.model.to(self.device)
        
        # Enable evaluation mode for inference
        self.model.eval()
        
        # Clear cache after loading
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def generate(self, system_prompt: str, user_text: str, settings: Optional[InferenceSettings] = None) -> str:
        settings = settings or InferenceSettings()

        # Simple chat-style prompt for instruct models
        prompt = f"<|system|>You are a helpful legal assistant. {system_prompt}</s>\n<|user|>{user_text}</s>\n<|assistant|>"
        
        # Optimize tokenization
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_input_tokens,
            padding=False,  # No padding needed for inference
        ).to(self.device)

        # Optimized generation config for speed
        gen_cfg = GenerationConfig(
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            top_p=settings.top_p,
            top_k=settings.top_k,
            repetition_penalty=settings.repetition_penalty,
            do_sample=settings.do_sample,
            pad_token_id=self.tokenizer.eos_token_id,
            use_cache=True,  # Enable KV cache for faster generation
            num_beams=1,     # Use greedy decoding for speed
            early_stopping=True,  # Stop early when possible
        )

        # Optimized generation with memory management
        with torch.no_grad():
            # Use torch.compile for faster inference if available
            if hasattr(torch, 'compile') and self.device == "cuda":
                try:
                    compiled_model = torch.compile(self.model)
                    output_ids = compiled_model.generate(**inputs, generation_config=gen_cfg)
                except Exception:
                    # Fallback to regular generation if compilation fails
                    output_ids = self.model.generate(**inputs, generation_config=gen_cfg)
            else:
                output_ids = self.model.generate(**inputs, generation_config=gen_cfg)

        # Decode only the new tokens for efficiency
        new_tokens = output_ids[0][inputs['input_ids'].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        
        # Clear memory after generation
        del inputs, output_ids, new_tokens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return text.strip()


TASK_PROMPTS: Dict[str, str] = {
    "classify": "Classify: NDA, lease, employment, service agreement, or other. One word + brief reason.",
    "clauses": "List numbered clauses from this legal text:",
    "simplify": "Simplify this legal text to plain language:",
    "ner": "Extract: parties, dates, money, obligations. Format: Type: Value",
}


