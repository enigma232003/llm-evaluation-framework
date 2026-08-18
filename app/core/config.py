import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "LLM & RAG Evaluation Benchmark Framework"
    API_V1_STR: str = "/api/v1"
    DEFAULT_GOLDEN_DATASET_DIR: str = os.path.join(os.getcwd(), "data", "golden")

    class Config:
        case_sensitive = True

settings = Settings()
