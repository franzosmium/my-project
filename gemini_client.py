"""
BLUEPRINT ENGINE v3 - GEMINI CLIENT FACTORY
Centralized authentication adapter for Google Gemini.
Allows switching seamlessly between:
  1. Google Cloud Service Account (Vertex AI)
  2. Direct API Key (Google AI Studio)
by editing .env with zero code modifications elsewhere in the project.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.oauth2 import service_account

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")


def get_gemini_client() -> genai.Client:
    """
    Factory function returning an authenticated Google GenAI client.
    Reads GEMINI_AUTH_MODE from .env:
      - 'service_account' (default): Uses GCP Vertex AI + Service Account JSON
      - 'api_key': Uses Google AI Studio direct API key
    """
    auth_mode = os.getenv("GEMINI_AUTH_MODE", "service_account").strip().lower()

    if auth_mode in ("service_account", "vertex_ai", "gcp"):
        project_id = os.getenv("GCP_PROJECT_ID")
        key_file = os.getenv("GCP_KEY_FILE")
        location = os.getenv("GCP_LOCATION", "global")

        if not project_id:
            raise ValueError("GCP_PROJECT_ID is not defined in your .env file.")
        if not key_file:
            raise ValueError("GCP_KEY_FILE is not defined in your .env file.")

        key_path = Path(key_file)
        if not key_path.is_absolute():
            key_path = BASE_DIR / key_file

        if not key_path.exists():
            raise FileNotFoundError(f"Service account key file not found at: {key_path}")

        credentials = service_account.Credentials.from_service_account_file(
            str(key_path),
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )

        return genai.Client(
            vertexai=True,
            project=project_id,
            location=location,
            credentials=credentials
        )

    elif auth_mode in ("api_key", "direct"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not defined in your .env file.")
        return genai.Client(api_key=api_key)

    else:
        raise ValueError(
            f"Unknown GEMINI_AUTH_MODE: '{auth_mode}'. "
            "Please set GEMINI_AUTH_MODE='service_account' or 'api_key' in your .env file."
        )


def get_gemini_model_name() -> str:
    """Returns the default configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_gemini_image_model_name() -> str:
    """Returns the default configured Gemini image generation model name."""
    return os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image")
