"""
Summarizer Engine for Document Summarizer
Advanced AI-powered and traditional summarization with multiple methods
"""

import torch
import warnings
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
import time
from pathlib import Path

# AI/ML imports
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    BartForConditionalGeneration,
    T5ForConditionalGeneration,
    PegasusForConditionalGeneration,
)

# Traditional summarization imports
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.edmundson import EdmundsonSummarizer

# Import our utilities FIRST
from .utils import setup_logging, Config
from .text_processor import TextProcessor

# Set up logging BEFORE any code that uses logger
logger = setup_logging()

# ==========================================
# GENSIM IMPORTS - SAFE HANDLING
# ==========================================

try:
    from gensim.summarization import summarize as gensim_summarize
    from gensim.summarization.keywords import keywords as gensim_keywords

    GENSIM_AVAILABLE = True
    logger.info("Gensim summarization loaded successfully")
except ImportError as e:
    logger.warning(f"Gensim import failed: {e}")
    logger.info("Gensim summarization disabled - other methods will work fine")
    GENSIM_AVAILABLE = False

    # Create safe fallback functions
    def gensim_summarize(text, word_count=100):
        sentences = text.split(".")[:3]
        return ". ".join(sentences).strip() + "."

    def gensim_keywords(text):
        words = text.split()
        return ", ".join(words[:5])


# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


class DocumentSummarizer:
    """
    Advanced document summarization engine with multiple AI and traditional methods

    This class provides comprehensive summarization capabilities including:
    - Transformer-based AI summarization (BART, T5, Pegasus)
    - Traditional extractive methods (TextRank, LSA, Luhn)
    - Statistical summarization (Gensim)
    - Intelligent method selection and fallback
    - Quality scoring and confidence assessment
    - Large document chunk processing
    - Performance optimization
    """

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the DocumentSummarizer with configuration"""

        logger.info("Initializing DocumentSummarizer...")

        # Load configuration
        self.config = Config(config_path)

        # Initialize text processor
        self.text_processor = TextProcessor()

        # Device configuration (GPU vs CPU)
        self.device = self._setup_device()

        # Model storage
        self.models = {}
        self.tokenizers = {}
        self.pipelines = {}

        # Current active model
        self.current_model = None
        self.current_pipeline = None

        # Performance tracking
        self.performance_stats = {
            "total_summaries": 0,
            "successful_summaries": 0,
            "average_processing_time": 0,
            "model_usage": {},
        }

        # Load default model
        self._load_default_model()

        logger.info(f"DocumentSummarizer initialized successfully on {self.device}")

    def _setup_device(self) -> str:
        """Setup computation device (GPU/CPU)"""

        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU available: {gpu_name}")
        else:
            device = "cpu"
            logger.info("Using CPU for processing")

        return device

    def _load_default_model(self):
        """Load the default summarization model"""

        default_model = self.config.get(
            "models.default_summarizer", "facebook/bart-large-cnn"
        )

        try:
            self.load_model(default_model)
            logger.info(f"Default model loaded: {default_model}")
        except Exception as e:
            logger.error(f"Failed to load default model: {e}")
            logger.info("Will attempt to load fallback model when needed")

    # ========================
    # MODEL MANAGEMENT METHODS
    # ========================

    def load_model(self, model_name: str, force_reload: bool = False) -> bool:
        """
        Load a transformer model for summarization

        Args:
            model_name (str): Name/path of the model to load
            force_reload (bool): Force reload even if already loaded

        Returns:
            bool: True if successful, False otherwise
        """

        if model_name in self.models and not force_reload:
            logger.info(f"Model {model_name} already loaded")
            self.current_model = model_name
            self.current_pipeline = self.pipelines[model_name]
            return True

        logger.info(f"Loading model: {model_name}")

        try:
            start_time = time.time()

            # Create pipeline with proper error handling
            summarization_pipeline = pipeline(
                "summarization",
                model=model_name,
                device=0 if self.device == "cuda" else -1,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )

            # Store pipeline
            self.pipelines[model_name] = summarization_pipeline

            # Set as current
            self.current_model = model_name
            self.current_pipeline = summarization_pipeline

            load_time = time.time() - start_time
            logger.info(f"Model {model_name} loaded successfully in {load_time:.2f}s")

            return True

        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")

            # Try fallback model
            if model_name != "t5-small":
                logger.info("Attempting to load fallback model: t5-small")
                return self._load_fallback_model()

            return False

    def _load_fallback_model(self) -> bool:
        """Load a lightweight fallback model"""

        try:
            fallback_model = "t5-small"
            logger.info(f"Loading fallback model: {fallback_model}")

            # Simple pipeline creation for fallback
            pipeline_fallback = pipeline(
                "summarization",
                model=fallback_model,
                device=0 if self.device == "cuda" else -1,
            )

            self.pipelines[fallback_model] = pipeline_fallback
            self.current_model = fallback_model
            self.current_pipeline = pipeline_fallback

            logger.info("Fallback model loaded successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to load fallback model: {e}")
            return False

    def switch_model(self, model_name: str) -> bool:
        """
        Switch to a different model

        Args:
            model_name (str): Name of model to switch to

        Returns:
            bool: True if successful
        """

        if model_name in self.pipelines:
            self.current_model = model_name
            self.current_pipeline = self.pipelines[model_name]
            logger.info(f"Switched to model: {model_name}")
            return True
        else:
            logger.info(f"Model {model_name} not loaded, attempting to load...")
            return self.load_model(model_name)

    def get_available_models(self) -> List[str]:
        """Get list of available/loaded models"""

        # Models from config
        config_models = []
        alternatives = self.config.get("models.alternatives", [])
        for model in alternatives:
            if isinstance(model, dict):
                config_models.append(model.get("model_id", ""))
            else:
                config_models.append(str(model))

        # Add currently loaded models
        loaded_models = list(self.pipelines.keys())

        # Combine and deduplicate
        all_models = list(set(config_models + loaded_models))
        return [m for m in all_models if m]  # Remove empty strings

    def get_model_info(self, model_name: str = None) -> Dict[str, Any]:
        """Get information about a model"""

        if model_name is None:
            model_name = self.current_model

        if not model_name:
            return {"error": "No model specified or loaded"}

        # Get model config from alternatives
        alternatives = self.config.get("models.alternatives", [])
        for model in alternatives:
            if isinstance(model, dict) and model.get("model_id") == model_name:
                return {
                    "name": model.get("name", model_name),
                    "model_id": model_name,
                    "description": model.get("description", "No description available"),
                    "max_input_length": model.get("max_input_length", 1024),
                    "loaded": model_name in self.pipelines,
                    "is_current": model_name == self.current_model,
                }

        # Default info for unknown models
        return {
            "name": model_name,
            "model_id": model_name,
            "description": "Model information not available",
            "max_input_length": 1024,
            "loaded": model_name in self.pipelines,
            "is_current": model_name == self.current_model,
        }

    # ========================
    # TRANSFORMER SUMMARIZATION METHODS
    # ========================

    def summarize_with_transformer(
        self, text: str, max_length: int = 150, min_length: int = 50, **kwargs
    ) -> Dict[str, Any]:
        """
        Generate summary using transformer models (BART, T5, etc.)

        Args:
            text (str): Input text to summarize
            max_length (int): Maximum summary length in tokens
            min_length (int): Minimum summary length in tokens
            **kwargs: Additional parameters for the model

        Returns:
            Dict containing summary and metadata
        """

        if not self.current_pipeline:
            return self._create_error_result("No transformer model loaded")

        logger.debug(f"Summarizing with {self.current_model}")
        start_time = time.time()

        try:
            # Get model info for token limits
            model_info = self.get_model_info()
            max_input_length = model_info.get("max_input_length", 1024)

            # Check if text needs chunking
            estimated_tokens = len(text.split()) * 1.3  # Rough estimation

            if estimated_tokens > max_input_length:
                logger.info("Text too long, using chunk-based summarization")
                return self._chunk_based_summarization(
                    text, max_length, min_length, **kwargs
                )
            else:
                return self._direct_summarization(
                    text, max_length, min_length, **kwargs
                )

        except Exception as e:
            error_msg = f"Transformer summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    def _direct_summarization(
        self, text: str, max_length: int, min_length: int, **kwargs
    ) -> Dict[str, Any]:
        """Direct summarization for texts within token limits"""

        start_time = time.time()

        try:
            # Set default parameters
            summarization_params = {
                "max_length": max_length,
                "min_length": min_length,
                "do_sample": kwargs.get("do_sample", False),
                "temperature": kwargs.get("temperature", 1.0),
                "top_p": kwargs.get("top_p", 1.0),
                "repetition_penalty": kwargs.get("repetition_penalty", 1.0),
            }

            # Generate summary
            logger.debug("Generating summary with transformer model...")
            result = self.current_pipeline(text, **summarization_params)

            summary_text = result[0]["summary_text"]
            processing_time = time.time() - start_time

            # Calculate quality metrics
            quality_score = self._calculate_summary_quality(text, summary_text)

            return {
                "summary": summary_text,
                "method": "transformer",
                "model_name": self.current_model,
                "success": True,
                "processing_time": processing_time,
                "word_count": len(summary_text.split()),
                "character_count": len(summary_text),
                "compression_ratio": len(summary_text) / len(text),
                "quality_score": quality_score,
                "parameters_used": summarization_params,
            }

        except Exception as e:
            error_msg = f"Direct summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    def _chunk_based_summarization(
        self, text: str, max_length: int, min_length: int, **kwargs
    ) -> Dict[str, Any]:
        """Summarization for large texts using chunking"""

        start_time = time.time()

        try:
            # Get optimal chunk size for current model
            model_info = self.get_model_info()
            max_input_length = model_info.get("max_input_length", 1024)

            # Use text processor to create chunks
            chunk_size = min(max_input_length * 3, 2000)  # Conservative chunk size
            chunks = self.text_processor.split_into_chunks(
                text, max_chunk_size=chunk_size, overlap_size=100, method="smart"
            )

            logger.info(f"Processing {len(chunks)} chunks for summarization")

            # Summarize each chunk
            chunk_summaries = []
            chunk_length = max_length // len(chunks) if len(chunks) > 1 else max_length
            chunk_min_length = max(min_length // len(chunks), 20)

            for i, chunk in enumerate(chunks):
                logger.debug(f"Processing chunk {i+1}/{len(chunks)}")

                chunk_result = self._direct_summarization(
                    chunk["text"], chunk_length + 20, chunk_min_length  # Slight buffer
                )

                if chunk_result["success"]:
                    chunk_summaries.append(chunk_result["summary"])
                else:
                    logger.warning(f"Chunk {i+1} summarization failed")
                    # Use first 100 words as fallback
                    fallback = " ".join(chunk["text"].split()[:100])
                    chunk_summaries.append(fallback)

            # Combine chunk summaries
            combined_summary = " ".join(chunk_summaries)

            # If combined summary is still too long, summarize it again
            if len(combined_summary.split()) > max_length:
                logger.debug(
                    "Combined summary too long, performing final summarization"
                )
                final_result = self._direct_summarization(
                    combined_summary, max_length, min_length
                )

                if final_result["success"]:
                    final_summary = final_result["summary"]
                else:
                    # Fallback: truncate
                    final_summary = " ".join(combined_summary.split()[:max_length])
            else:
                final_summary = combined_summary

            processing_time = time.time() - start_time
            quality_score = self._calculate_summary_quality(text, final_summary)

            return {
                "summary": final_summary,
                "method": "transformer_chunked",
                "model_name": self.current_model,
                "success": True,
                "processing_time": processing_time,
                "word_count": len(final_summary.split()),
                "character_count": len(final_summary),
                "compression_ratio": len(final_summary) / len(text),
                "quality_score": quality_score,
                "chunks_processed": len(chunks),
                "chunk_summaries_count": len(chunk_summaries),
            }

        except Exception as e:
            error_msg = f"Chunk-based summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    # ========================
    # TRADITIONAL SUMMARIZATION METHODS
    # ========================

    def summarize_with_textrank(
        self, text: str, sentence_count: int = 3, **kwargs
    ) -> Dict[str, Any]:
        """
        Generate summary using TextRank algorithm

        Args:
            text (str): Input text
            sentence_count (int): Number of sentences in summary

        Returns:
            Dict containing summary and metadata
        """

        start_time = time.time()

        try:
            logger.debug("Generating TextRank summary...")

            # Parse text
            parser = PlaintextParser.from_string(text, Tokenizer("english"))

            # Create summarizer
            summarizer = TextRankSummarizer()

            # Configure if stemmer is available
            try:
                summarizer.stop_words = self.text_processor.stopwords
            except:
                pass

            # Generate summary
            summary_sentences = summarizer(parser.document, sentence_count)
            summary_text = " ".join([str(sentence) for sentence in summary_sentences])

            processing_time = time.time() - start_time
            quality_score = self._calculate_summary_quality(text, summary_text)

            return {
                "summary": summary_text,
                "method": "textrank",
                "success": True,
                "processing_time": processing_time,
                "sentence_count": len(summary_sentences),
                "word_count": len(summary_text.split()),
                "character_count": len(summary_text),
                "compression_ratio": len(summary_text) / len(text),
                "quality_score": quality_score,
            }

        except Exception as e:
            error_msg = f"TextRank summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    def summarize_with_lsa(
        self, text: str, sentence_count: int = 3, **kwargs
    ) -> Dict[str, Any]:
        """
        Generate summary using Latent Semantic Analysis (LSA)

        Args:
            text (str): Input text
            sentence_count (int): Number of sentences in summary

        Returns:
            Dict containing summary and metadata
        """

        start_time = time.time()

        try:
            logger.debug("Generating LSA summary...")

            # Parse text
            parser = PlaintextParser.from_string(text, Tokenizer("english"))

            # Create summarizer
            summarizer = LsaSummarizer()

            # Configure stop words
            try:
                summarizer.stop_words = self.text_processor.stopwords
            except:
                pass

            # Generate summary
            summary_sentences = summarizer(parser.document, sentence_count)
            summary_text = " ".join([str(sentence) for sentence in summary_sentences])

            processing_time = time.time() - start_time
            quality_score = self._calculate_summary_quality(text, summary_text)

            return {
                "summary": summary_text,
                "method": "lsa",
                "success": True,
                "processing_time": processing_time,
                "sentence_count": len(summary_sentences),
                "word_count": len(summary_text.split()),
                "character_count": len(summary_text),
                "compression_ratio": len(summary_text) / len(text),
                "quality_score": quality_score,
            }

        except Exception as e:
            error_msg = f"LSA summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    def summarize_with_luhn(
        self, text: str, sentence_count: int = 3, **kwargs
    ) -> Dict[str, Any]:
        """
        Generate summary using Luhn algorithm

        Args:
            text (str): Input text
            sentence_count (int): Number of sentences in summary

        Returns:
            Dict containing summary and metadata
        """

        start_time = time.time()

        try:
            logger.debug("Generating Luhn summary...")

            # Parse text
            parser = PlaintextParser.from_string(text, Tokenizer("english"))

            # Create summarizer
            summarizer = LuhnSummarizer()

            # Configure stop words
            try:
                summarizer.stop_words = self.text_processor.stopwords
            except:
                pass

            # Generate summary
            summary_sentences = summarizer(parser.document, sentence_count)
            summary_text = " ".join([str(sentence) for sentence in summary_sentences])

            processing_time = time.time() - start_time
            quality_score = self._calculate_summary_quality(text, summary_text)

            return {
                "summary": summary_text,
                "method": "luhn",
                "success": True,
                "processing_time": processing_time,
                "sentence_count": len(summary_sentences),
                "word_count": len(summary_text.split()),
                "character_count": len(summary_text),
                "compression_ratio": len(summary_text) / len(text),
                "quality_score": quality_score,
            }

        except Exception as e:
            error_msg = f"Luhn summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    def summarize_with_gensim(
        self, text: str, word_count: int = 100, **kwargs
    ) -> Dict[str, Any]:
        """
        Generate summary using Gensim statistical summarization

        Args:
            text (str): Input text
            word_count (int): Target word count for summary

        Returns:
            Dict containing summary and metadata
        """

        # Check if Gensim is available
        if not GENSIM_AVAILABLE:
            return self._create_error_result(
                "Gensim is not available due to library compatibility issues"
            )

        start_time = time.time()

        try:
            logger.debug("Generating Gensim summary...")

            # Check minimum text length for Gensim
            if len(text.split()) < 20:
                return self._create_error_result(
                    "Text too short for Gensim summarization (minimum 20 words)"
                )

            # Generate summary
            try:
                summary_text = gensim_summarize(text, word_count=word_count)
            except ValueError as e:
                if "input must have more than one sentence" in str(e).lower():
                    # Fallback: return first N words
                    words = text.split()
                    summary_text = " ".join(words[:word_count])
                else:
                    raise e

            if not summary_text or summary_text.strip() == "":
                return self._create_error_result("Gensim failed to generate summary")

            processing_time = time.time() - start_time
            quality_score = self._calculate_summary_quality(text, summary_text)

            return {
                "summary": summary_text,
                "method": "gensim",
                "success": True,
                "processing_time": processing_time,
                "word_count": len(summary_text.split()),
                "character_count": len(summary_text),
                "compression_ratio": len(summary_text) / len(text),
                "quality_score": quality_score,
                "target_word_count": word_count,
            }

        except Exception as e:
            error_msg = f"Gensim summarization failed: {str(e)}"
            logger.error(error_msg)
            return self._create_error_result(error_msg)

    # ========================
    # MAIN SUMMARIZATION ORCHESTRATOR
    # ========================

    def summarize_document(
        self, text: str, methods: List[str] = None, **kwargs
    ) -> Dict[str, Any]:
        """
        Generate summaries using multiple methods and return comprehensive results

        Args:
            text (str): Input text to summarize
            methods (List[str]): List of methods to use ['transformer', 'textrank', 'lsa', 'gensim']
            **kwargs: Parameters for summarization methods

        Returns:
            Dict containing all summaries and analysis
        """

        logger.info(
            f"Starting document summarization with {len(methods) if methods else 'default'} methods"
        )
        start_time = time.time()

        # Default methods if none specified
        if methods is None:
            methods = ["transformer", "textrank", "lsa"]

        # Prepare text for summarization
        preparation_result = self.text_processor.prepare_for_summarization(text)
        prepared_text = preparation_result["cleaned_text"]

        if not prepared_text:
            return self._create_empty_result("No text content to summarize")

        # Extract parameters
        max_length = kwargs.get("max_length", 150)
        min_length = kwargs.get("min_length", 50)
        sentence_count = kwargs.get("sentence_count", 3)
        word_count = kwargs.get("word_count", 100)

        # Results container
        results = {
            "input_analysis": {
                "original_length": len(text),
                "cleaned_length": len(prepared_text),
                "word_count": preparation_result["statistics"]["word_count"],
                "sentence_count": preparation_result["statistics"]["sentence_count"],
                "language": preparation_result["statistics"]["language"]["name"],
                "complexity": preparation_result["statistics"]["text_complexity"],
                "readiness_score": preparation_result["processing_metadata"][
                    "readiness_score"
                ],
            },
            "summaries": {},
            "performance": {},
            "recommendations": [],
        }

        # Generate summaries with each method
        logger.info(f"Generating summaries using methods: {', '.join(methods)}")

        for method in methods:
            method_start_time = time.time()
            logger.debug(f"Processing with method: {method}")

            try:
                if method == "transformer":
                    # Remove conflicting parameters from kwargs
                    transformer_kwargs = {
                        k: v
                        for k, v in kwargs.items()
                        if k not in ["max_length", "min_length"]
                    }
                    result = self.summarize_with_transformer(
                        prepared_text,
                        max_length=max_length,
                        min_length=min_length,
                        **transformer_kwargs,
                    )
                elif method == "textrank":
                    # Remove conflicting parameters from kwargs
                    textrank_kwargs = {
                        k: v for k, v in kwargs.items() if k != "sentence_count"
                    }
                    result = self.summarize_with_textrank(
                        prepared_text, sentence_count=sentence_count, **textrank_kwargs
                    )
                elif method == "lsa":
                    # Remove conflicting parameters from kwargs
                    lsa_kwargs = {
                        k: v for k, v in kwargs.items() if k != "sentence_count"
                    }
                    result = self.summarize_with_lsa(
                        prepared_text, sentence_count=sentence_count, **lsa_kwargs
                    )
                elif method == "luhn":
                    # Remove conflicting parameters from kwargs
                    luhn_kwargs = {
                        k: v for k, v in kwargs.items() if k != "sentence_count"
                    }
                    result = self.summarize_with_luhn(
                        prepared_text, sentence_count=sentence_count, **luhn_kwargs
                    )
                elif method == "gensim":
                    # Remove conflicting parameters from kwargs
                    gensim_kwargs = {
                        k: v for k, v in kwargs.items() if k != "word_count"
                    }
                    result = self.summarize_with_gensim(
                        prepared_text, word_count=word_count, **gensim_kwargs
                    )
                else:
                    result = self._create_error_result(f"Unknown method: {method}")

                results["summaries"][method] = result

                # Track performance
                method_time = time.time() - method_start_time
                results["performance"][method] = {
                    "processing_time": method_time,
                    "success": result.get("success", False),
                    "words_per_second": (
                        result.get("word_count", 0) / method_time
                        if method_time > 0
                        else 0
                    ),
                }

                if result.get("success"):
                    logger.debug(
                        f"{method} completed successfully in {method_time:.2f}s"
                    )
                else:
                    logger.warning(
                        f"{method} failed: {result.get('summary', 'Unknown error')}"
                    )

            except Exception as e:
                error_msg = f"Method {method} crashed: {str(e)}"
                logger.error(error_msg)
                results["summaries"][method] = self._create_error_result(error_msg)
                results["performance"][method] = {
                    "processing_time": time.time() - method_start_time,
                    "success": False,
                    "words_per_second": 0,
                }

        # Select best summary
        best_summary = self._select_best_summary(results["summaries"])
        results["recommended"] = best_summary

        # Generate recommendations
        results["recommendations"] = self._generate_recommendations(
            results["summaries"], preparation_result, results["performance"]
        )

        # Overall performance stats
        total_time = time.time() - start_time
        results["overall_performance"] = {
            "total_processing_time": total_time,
            "methods_attempted": len(methods),
            "methods_successful": sum(
                1 for r in results["summaries"].values() if r.get("success")
            ),
            "average_quality_score": self._calculate_average_quality(
                results["summaries"]
            ),
        }

        # Update global stats
        self._update_performance_stats(results)

        logger.info(f"Document summarization completed in {total_time:.2f}s")
        return results

    def _select_best_summary(self, summaries: Dict[str, Any]) -> Dict[str, Any]:
        """Select the best summary from available options"""

        # Priority order for methods (higher number = higher priority)
        method_priorities = {
            "transformer": 4,
            "textrank": 3,
            "lsa": 2,
            "gensim": 2,
            "luhn": 1,
        }

        best_summary = None
        best_score = -1

        for method, result in summaries.items():
            if not result.get("success", False):
                continue

            # Calculate composite score
            quality_score = result.get("quality_score", 0.5)
            method_priority = method_priorities.get(method, 1)
            processing_time = result.get("processing_time", float("inf"))

            # Composite score (quality weighted by method priority, penalized by slow processing)
            composite_score = (quality_score * method_priority) / max(
                processing_time, 0.1
            )

            if composite_score > best_score:
                best_score = composite_score
                best_summary = {
                    "summary": result["summary"],
                    "method": method,
                    "quality_score": quality_score,
                    "composite_score": composite_score,
                    "confidence": self._calculate_confidence(result, method_priority),
                }

        if best_summary is None:
            return {
                "summary": "Unable to generate summary",
                "method": "none",
                "quality_score": 0.0,
                "composite_score": 0.0,
                "confidence": 0.0,
            }

        return best_summary

    def _calculate_confidence(
        self, result: Dict[str, Any], method_priority: int
    ) -> float:
        """Calculate confidence score for a summary"""

        base_confidence = 0.5

        # Boost confidence based on method priority
        method_boost = method_priority * 0.1

        # Boost confidence based on quality score
        quality_boost = result.get("quality_score", 0.5) * 0.3

        # Reduce confidence for very short summaries
        word_count = result.get("word_count", 0)
        length_penalty = 0.1 if word_count < 20 else 0

        confidence = min(
            1.0, base_confidence + method_boost + quality_boost - length_penalty
        )
        return confidence

    def _calculate_average_quality(self, summaries: Dict[str, Any]) -> float:
        """Calculate average quality score across successful summaries"""

        successful_summaries = [
            result for result in summaries.values() if result.get("success", False)
        ]

        if not successful_summaries:
            return 0.0

        total_quality = sum(
            result.get("quality_score", 0.5) for result in successful_summaries
        )
        return total_quality / len(successful_summaries)

    # ========================
    # QUALITY ASSESSMENT METHODS
    # ========================

    def _calculate_summary_quality(
        self, original_text: str, summary_text: str
    ) -> float:
        """
        Calculate quality score for a summary based on various metrics

        Args:
            original_text (str): Original input text
            summary_text (str): Generated summary

        Returns:
            float: Quality score between 0 and 1
        """

        if not summary_text or not original_text:
            return 0.0

        try:
            # Basic metrics
            original_words = original_text.split()
            summary_words = summary_text.split()

            if not summary_words:
                return 0.0

            # 1. Compression ratio (should be reasonable, not too high or low)
            compression_ratio = len(summary_words) / len(original_words)
            compression_score = self._score_compression_ratio(compression_ratio)

            # 2. Coverage (how much of the original content is represented)
            coverage_score = self._calculate_content_coverage(
                original_text, summary_text
            )

            # 3. Coherence (basic readability check)
            coherence_score = self._calculate_coherence(summary_text)

            # 4. Information density (avoid repetition)
            density_score = self._calculate_information_density(summary_text)

            # Weighted average
            quality_score = (
                compression_score * 0.2
                + coverage_score * 0.4
                + coherence_score * 0.2
                + density_score * 0.2
            )

            return min(1.0, max(0.0, quality_score))

        except Exception as e:
            logger.warning(f"Quality calculation failed: {e}")
            return 0.5  # Default middle score

    def _score_compression_ratio(self, ratio: float) -> float:
        """Score compression ratio (optimal range: 0.1 to 0.4)"""

        if 0.15 <= ratio <= 0.35:
            return 1.0  # Optimal range
        elif 0.1 <= ratio <= 0.5:
            return 0.8  # Good range
        elif 0.05 <= ratio <= 0.7:
            return 0.6  # Acceptable range
        else:
            return 0.3  # Poor compression

    def _calculate_content_coverage(self, original: str, summary: str) -> float:
        """Calculate how well the summary covers the original content"""

        try:
            # Use key phrases from original text
            original_phrases = self.text_processor.extract_key_phrases(
                original, max_phrases=10
            )

            if not original_phrases:
                return 0.5  # Default if no key phrases found

            # Count how many key phrases appear in summary
            summary_lower = summary.lower()
            covered_phrases = 0

            for phrase_info in original_phrases:
                phrase = phrase_info["text"].lower()
                if phrase in summary_lower:
                    covered_phrases += 1

            coverage = covered_phrases / len(original_phrases)
            return coverage

        except Exception as e:
            logger.warning(f"Coverage calculation failed: {e}")
            return 0.5

    def _calculate_coherence(self, text: str) -> float:
        """Calculate coherence score based on readability metrics"""

        try:
            stats = self.text_processor.get_text_statistics(text)
            readability = stats.get("readability_score", 50)

            # Convert readability score to 0-1 scale
            # Higher readability = higher coherence
            coherence = readability / 100

            # Penalty for very short summaries
            word_count = stats.get("word_count", 0)
            if word_count < 10:
                coherence *= 0.5

            return min(1.0, max(0.0, coherence))

        except Exception as e:
            logger.warning(f"Coherence calculation failed: {e}")
            return 0.5

    def _calculate_information_density(self, text: str) -> float:
        """Calculate information density (avoid repetition)"""

        try:
            words = text.lower().split()

            if len(words) < 5:
                return 0.5

            # Calculate unique word ratio
            unique_words = len(set(words))
            total_words = len(words)

            density = unique_words / total_words

            # Normalize to 0-1 scale (0.5-0.9 is typical for good summaries)
            normalized_density = min(1.0, density * 1.5)

            return normalized_density

        except Exception as e:
            logger.warning(f"Information density calculation failed: {e}")
            return 0.5

    # ========================
    # UTILITY METHODS
    # ========================

    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """Create standardized error result"""

        return {
            "summary": error_message,
            "method": "error",
            "success": False,
            "processing_time": 0.0,
            "word_count": 0,
            "character_count": 0,
            "compression_ratio": 0.0,
            "quality_score": 0.0,
        }

    def _create_empty_result(self, message: str) -> Dict[str, Any]:
        """Create result for empty/invalid input"""

        return {
            "input_analysis": {
                "original_length": 0,
                "cleaned_length": 0,
                "word_count": 0,
                "sentence_count": 0,
                "language": "Unknown",
                "complexity": "empty",
                "readiness_score": 0.0,
            },
            "summaries": {},
            "recommended": {
                "summary": message,
                "method": "none",
                "quality_score": 0.0,
                "confidence": 0.0,
            },
            "performance": {},
            "recommendations": [message],
            "overall_performance": {
                "total_processing_time": 0.0,
                "methods_attempted": 0,
                "methods_successful": 0,
                "average_quality_score": 0.0,
            },
        }

    def _generate_recommendations(
        self,
        summaries: Dict[str, Any],
        preparation_result: Dict[str, Any],
        performance: Dict[str, Any],
    ) -> List[str]:
        """Generate recommendations based on summarization results"""

        recommendations = []

        # Check success rates
        successful_methods = sum(1 for r in summaries.values() if r.get("success"))
        total_methods = len(summaries)

        if successful_methods == 0:
            recommendations.append(
                "No summarization methods succeeded - check text quality and length"
            )
        elif successful_methods < total_methods:
            recommendations.append(
                f"Only {successful_methods}/{total_methods} methods succeeded - consider text preprocessing"
            )

        # Performance recommendations
        for method, perf in performance.items():
            if perf["processing_time"] > 30:
                recommendations.append(
                    f"{method} method is slow - consider using smaller model or shorter text"
                )

        # Quality recommendations
        for method, result in summaries.items():
            if result.get("success") and result.get("quality_score", 0) < 0.4:
                recommendations.append(
                    f"{method} summary quality is low - try different parameters"
                )

        # Text-specific recommendations
        readiness_score = preparation_result["processing_metadata"]["readiness_score"]
        if readiness_score < 0.6:
            recommendations.append(
                "Text may need additional preprocessing for optimal results"
            )

        word_count = preparation_result["statistics"]["word_count"]
        if word_count < 50:
            recommendations.append("Text is very short - summary may not be meaningful")
        elif word_count > 5000:
            recommendations.append(
                "Text is very long - consider chunking for better performance"
            )

        return (
            recommendations
            if recommendations
            else ["All summarization methods performed well"]
        )

    def _update_performance_stats(self, results: Dict[str, Any]):
        """Update global performance statistics"""

        self.performance_stats["total_summaries"] += 1

        if results["overall_performance"]["methods_successful"] > 0:
            self.performance_stats["successful_summaries"] += 1

        # Update average processing time
        current_time = results["overall_performance"]["total_processing_time"]
        total = self.performance_stats["total_summaries"]
        current_avg = self.performance_stats["average_processing_time"]

        new_avg = ((current_avg * (total - 1)) + current_time) / total
        self.performance_stats["average_processing_time"] = new_avg

        # Update model usage stats
        for method, result in results["summaries"].items():
            if result.get("success"):
                if method not in self.performance_stats["model_usage"]:
                    self.performance_stats["model_usage"][method] = 0
                self.performance_stats["model_usage"][method] += 1

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get overall performance statistics"""

        return {
            "total_summaries_processed": self.performance_stats["total_summaries"],
            "success_rate": (
                self.performance_stats["successful_summaries"]
                / max(self.performance_stats["total_summaries"], 1)
            ),
            "average_processing_time": self.performance_stats[
                "average_processing_time"
            ],
            "model_usage_stats": self.performance_stats["model_usage"].copy(),
            "current_model": self.current_model,
            "available_models": self.get_available_models(),
            "device": self.device,
        }

    def reset_performance_stats(self):
        """Reset performance statistics"""

        self.performance_stats = {
            "total_summaries": 0,
            "successful_summaries": 0,
            "average_processing_time": 0,
            "model_usage": {},
        }
        logger.info("Performance statistics reset")
