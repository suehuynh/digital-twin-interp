"""Shared pytest setup: load .env so tests can reach gated Hugging Face models."""

from dotenv import load_dotenv

load_dotenv()
