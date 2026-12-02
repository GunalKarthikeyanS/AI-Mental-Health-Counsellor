"""Settings in one place. Override any of them with environment variables."""
import os

EMOTION_MODEL = os.getenv("MHC_EMOTION_MODEL", "Gunal13/distilbert-emotion")
LLM_MODEL = os.getenv("MHC_LLM", "llama3.2")          # local model served by Ollama
NUM_GPU = int(os.getenv("MHC_NUM_GPU", "0"))          # 0 = CPU only