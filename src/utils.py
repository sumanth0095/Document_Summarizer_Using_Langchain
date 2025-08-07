"""
Utility functions for the Document Summarizer project
"""

import os
import logging
import yaml
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


# In src/utils.py, update the setup_logging function:
def setup_logging(log_level: str = None) -> logging.Logger:
    """Setup logging configuration with proper encoding"""

    if log_level is None:
        log_level = os.getenv("LOG_LEVEL", "INFO")

    Path("logs").mkdir(exist_ok=True)

    # Configure logging with UTF-8 encoding
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # File handler with UTF-8 encoding
    file_handler = logging.FileHandler(
        f'logs/app_{datetime.now().strftime("%Y%m%d")}.log', encoding="utf-8"
    )
    file_handler.setFormatter(logging.Formatter(log_format))

    # Stream handler without problematic characters
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter(log_format))

    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[file_handler, stream_handler],
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized with level: {log_level}")

    return logger


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file

    Args:
        config_path: Path to configuration file

    Returns:
        Dictionary containing configuration settings
    """
    try:
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        # Validate that config was loaded
        if not config:
            raise ValueError("Configuration file is empty or invalid")

        return config

    except FileNotFoundError as e:
        print(f"Error: {e}")
        return {}
    except yaml.YAMLError as e:
        print(f"Error parsing YAML file: {e}")
        return {}
    except Exception as e:
        print(f"Unexpected error loading config: {e}")
        return {}


def get_env_var(key: str, default: Any = None, var_type: type = str) -> Any:
    """
    Get environment variable with type conversion

    Args:
        key: Environment variable name
        default: Default value if variable not found
        var_type: Type to convert the variable to

    Returns:
        Environment variable value converted to specified type
    """
    value = os.getenv(key, default)

    if value is None:
        return default

    try:
        if var_type == bool:
            return str(value).lower() in ("true", "1", "yes", "on")
        elif var_type == int:
            return int(value)
        elif var_type == float:
            return float(value)
        else:
            return str(value)
    except (ValueError, TypeError):
        return default


def get_file_hash(file_path: str) -> str:
    """
    Generate MD5 hash for a file

    Args:
        file_path: Path to the file

    Returns:
        MD5 hash string
    """
    hash_md5 = hashlib.md5()
    try:
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception as e:
        print(f"Error generating file hash: {e}")
        return ""


def validate_file_size(file_size: int, max_size: int = None) -> bool:
    """
    Validate if file size is within allowed limits

    Args:
        file_size: Size of file in bytes
        max_size: Maximum allowed size in bytes

    Returns:
        True if file size is valid, False otherwise
    """
    if max_size is None:
        max_size = get_env_var("MAX_FILE_SIZE", 10485760, int)  # 10MB default

    return file_size <= max_size


def ensure_directory(directory: str) -> None:
    """
    Ensure directory exists, create if it doesn't

    Args:
        directory: Directory path to ensure exists
    """
    Path(directory).mkdir(parents=True, exist_ok=True)


def get_supported_extensions() -> list:
    """
    Get list of supported file extensions from environment

    Returns:
        List of supported file extensions
    """
    extensions_str = get_env_var("ALLOWED_EXTENSIONS", "pdf,docx,txt,xlsx,pptx,html,md")
    return [f".{ext.strip()}" for ext in extensions_str.split(",")]


def format_file_size(size_bytes: int) -> str:
    """
    Convert file size in bytes to human readable format

    Args:
        size_bytes: Size in bytes

    Returns:
        Formatted size string (e.g., "1.5 MB")
    """
    if size_bytes == 0:
        return "0 B"

    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    size = float(size_bytes)

    while size >= 1024.0 and i < len(size_names) - 1:
        size /= 1024.0
        i += 1

    return f"{size:.1f} {size_names[i]}"


# Configuration class for easy access
class Config:
    """
    Configuration manager class
    """

    def __init__(self, config_file: str = "config.yaml"):
        self.config_data = load_config(config_file)
        self.logger = setup_logging()

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation

        Args:
            key: Configuration key (e.g., 'app.name' or 'models.default_summarizer')
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split(".")
        value = self.config_data

        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default

    def get_model_config(self, model_name: str = None) -> Dict[str, Any]:
        """
        Get model configuration

        Args:
            model_name: Name of the model, if None uses default

        Returns:
            Model configuration dictionary
        """
        if model_name is None:
            model_name = self.get("models.default_summarizer")

        alternatives = self.get("models.alternatives", [])
        for model in alternatives:
            if model.get("model_id") == model_name:
                return model

        # Return default if not found
        return {
            "name": "Default Model",
            "model_id": model_name,
            "description": "Default summarization model",
            "max_input_length": 1024,
        }

    def is_debug_enabled(self) -> bool:
        """Check if debug mode is enabled"""
        return self.get("app.debug", False) or get_env_var("DEBUG", False, bool)

    def get_max_file_size(self) -> int:
        """Get maximum file size in bytes"""
        return get_env_var("MAX_FILE_SIZE", 10485760, int)

    def get_supported_extensions(self) -> list:
        """Get supported file extensions"""
        return self.get("file_support.supported_extensions", [".pdf", ".docx", ".txt"])


# Create global config instance
config = Config()
