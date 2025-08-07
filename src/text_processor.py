"""
Text Processor Module for Document Summarizer
Handles text cleaning, analysis, and preparation for AI processing
"""

import re
import string
from typing import List, Dict, Any, Optional, Tuple
import logging

# NLP and text processing imports
import nltk
import spacy
from langdetect import detect, DetectorFactory
import unidecode
import ftfy

# Import our utilities
from .utils import setup_logging

# Set seed for consistent language detection
DetectorFactory.seed = 0

# Set up logging
logger = setup_logging()


class TextProcessor:
    """
    Advanced text preprocessing, cleaning, and analysis utilities

    This class provides comprehensive text processing capabilities including:
    - Text cleaning and normalization
    - Language detection and analysis
    - Key phrase extraction
    - Text chunking and splitting
    - Readability analysis
    - AI-optimized text preparation
    """

    def __init__(self):
        """Initialize the TextProcessor with required NLP resources"""

        logger.info("Initializing TextProcessor...")

        # Download and setup NLTK resources
        self._setup_nltk()

        # Setup spaCy model
        self._setup_spacy()

        # Initialize text statistics
        self.stats_cache = {}

        logger.info("TextProcessor initialized successfully")

    def _setup_nltk(self):
        """Download and setup required NLTK data"""

        required_datasets = [
            "punkt",  # Sentence tokenizer
            "stopwords",  # Stop words
            "averaged_perceptron_tagger",  # POS tagger
            "wordnet",  # WordNet database
            "vader_lexicon",  # Sentiment analysis
        ]

        logger.info("Setting up NLTK resources...")

        for dataset in required_datasets:
            try:
                nltk.data.find(f"tokenizers/{dataset}")
            except LookupError:
                try:
                    nltk.data.find(f"corpora/{dataset}")
                except LookupError:
                    try:
                        logger.info(f"Downloading NLTK dataset: {dataset}")
                        nltk.download(dataset, quiet=True)
                    except Exception as e:
                        logger.warning(f"Failed to download {dataset}: {e}")

        # Import NLTK components after download
        try:
            self.sent_tokenize = nltk.sent_tokenize
            self.word_tokenize = nltk.word_tokenize
            self.stopwords = set(nltk.corpus.stopwords.words("english"))
            logger.info("NLTK setup completed successfully")
        except Exception as e:
            logger.error(f"NLTK setup failed: {e}")
            self.sent_tokenize = None
            self.word_tokenize = None
            self.stopwords = set()

    def _setup_spacy(self):
        """Setup spaCy model for advanced NLP processing"""

        try:
            # Try to load the English model
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("spaCy English model loaded successfully")
        except OSError:
            logger.warning(
                "spaCy English model not found. Install with: python -m spacy download en_core_web_sm"
            )
            self.nlp = None

            # Try to create a blank model as fallback
            try:
                self.nlp = spacy.blank("en")
                logger.info("Created blank spaCy model as fallback")
            except Exception as e:
                logger.error(f"Failed to create spaCy model: {e}")
                self.nlp = None

    # ========================
    # TEXT CLEANING METHODS
    # ========================

    def clean_text(self, text: str, aggressive: bool = False) -> str:
        """
        Comprehensive text cleaning and normalization

        Args:
            text (str): Raw text to clean
            aggressive (bool): If True, applies more aggressive cleaning

        Returns:
            str: Cleaned and normalized text
        """

        if not text or not isinstance(text, str):
            return ""

        logger.debug(f"Cleaning text of length {len(text)}")

        # Step 1: Fix encoding issues
        text = self._fix_encoding(text)

        # Step 2: Normalize Unicode characters
        text = self._normalize_unicode(text)

        # Step 3: Clean whitespace
        text = self._clean_whitespace(text)

        # Step 4: Handle line breaks and formatting
        text = self._clean_formatting(text)

        # Step 5: Remove or fix special characters
        if aggressive:
            text = self._aggressive_cleaning(text)
        else:
            text = self._gentle_cleaning(text)

        # Step 6: Final whitespace cleanup
        text = self._final_cleanup(text)

        logger.debug(f"Cleaned text length: {len(text)}")
        return text.strip()

    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding issues in text"""
        try:
            # Use ftfy to fix encoding issues
            return ftfy.fix_text(text)
        except Exception as e:
            logger.warning(f"Encoding fix failed: {e}")
            return text

    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode characters to ASCII equivalents"""
        try:
            # Convert Unicode to ASCII equivalents
            return unidecode.unidecode(text)
        except Exception as e:
            logger.warning(f"Unicode normalization failed: {e}")
            return text

    def _clean_whitespace(self, text: str) -> str:
        """Clean and normalize whitespace"""

        # Replace multiple whitespace with single space
        text = re.sub(r"\s+", " ", text)

        # Fix whitespace around punctuation
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        text = re.sub(r"([.,!?;:])\s*", r"\1 ", text)

        return text

    def _clean_formatting(self, text: str) -> str:
        """Clean formatting characters and line breaks"""

        # Replace multiple line breaks with double line break
        text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)

        # Replace single line breaks within sentences with space
        text = re.sub(r"(?<![.!?])\n(?![A-Z])", " ", text)

        # Clean up bullet points and lists
        text = re.sub(r"^\s*[-•*]\s+", "• ", text, flags=re.MULTILINE)

        return text

    def _gentle_cleaning(self, text: str) -> str:
        """Gentle cleaning - preserves most punctuation and formatting"""

        # Remove excessive punctuation (3+ repeated characters)
        text = re.sub(r"([.!?]){3,}", r"\1\1", text)

        # Remove non-printable characters but keep basic punctuation
        text = re.sub(r'[^\w\s.,!?;:()\-"\'@#$%&+=<>/\\\[\]{}|`~]', " ", text)

        return text

    def _aggressive_cleaning(self, text: str) -> str:
        """Aggressive cleaning - removes most special characters"""

        # Keep only letters, numbers, basic punctuation, and whitespace
        text = re.sub(r'[^\w\s.,!?;:()\-"]', " ", text)

        # Remove excessive punctuation
        text = re.sub(r"([.,!?;:]){2,}", r"\1", text)

        return text

    def _final_cleanup(self, text: str) -> str:
        """Final cleanup pass"""

        # Remove multiple spaces
        text = re.sub(r" +", " ", text)

        # Clean up spacing around punctuation (final pass)
        text = re.sub(r" +([.,!?;:])", r"\1", text)
        text = re.sub(r"([.,!?;:]) +", r"\1 ", text)

        # Remove leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(line for line in lines if line)

        return text

    # ========================
    # TEXT ANALYSIS METHODS
    # ========================

    def detect_language(self, text: str) -> Dict[str, Any]:
        """
        Detect the language of the input text

        Args:
            text (str): Text to analyze

        Returns:
            Dict containing language code, name, and confidence
        """

        if not text or len(text.strip()) < 10:
            return {"code": "unknown", "name": "Unknown", "confidence": 0.0}

        try:
            # Use langdetect library
            detected_lang = detect(text)

            # Map language codes to names
            language_names = {
                "en": "English",
                "es": "Spanish",
                "fr": "French",
                "de": "German",
                "it": "Italian",
                "pt": "Portuguese",
                "ru": "Russian",
                "ja": "Japanese",
                "zh": "Chinese",
                "ar": "Arabic",
            }

            return {
                "code": detected_lang,
                "name": language_names.get(
                    detected_lang, f"Language ({detected_lang})"
                ),
                "confidence": 0.95,  # langdetect doesn't provide confidence scores
            }

        except Exception as e:
            logger.warning(f"Language detection failed: {e}")
            return {
                "code": "en",  # Default to English
                "name": "English (default)",
                "confidence": 0.5,
            }

    def extract_key_phrases(
        self, text: str, max_phrases: int = 15
    ) -> List[Dict[str, Any]]:
        """
        Extract key phrases and named entities from text

        Args:
            text (str): Input text
            max_phrases (int): Maximum number of phrases to return

        Returns:
            List of dictionaries containing phrase information
        """

        if not text or not self.nlp:
            return []

        try:
            # Process text with spaCy
            doc = self.nlp(text[:1000000])  # Limit to 1M characters for memory

            key_phrases = []

            # Extract named entities
            for ent in doc.ents:
                if len(ent.text.strip()) > 2:  # Skip very short entities
                    key_phrases.append(
                        {
                            "text": ent.text.strip(),
                            "type": "named_entity",
                            "category": ent.label_,
                            "importance": self._calculate_phrase_importance(
                                ent.text, text
                            ),
                        }
                    )

            # Extract noun phrases
            for chunk in doc.noun_chunks:
                if len(chunk.text.strip()) > 3:  # Skip very short phrases
                    key_phrases.append(
                        {
                            "text": chunk.text.strip(),
                            "type": "noun_phrase",
                            "category": "noun_phrase",
                            "importance": self._calculate_phrase_importance(
                                chunk.text, text
                            ),
                        }
                    )

            # Remove duplicates and sort by importance
            unique_phrases = {}
            for phrase in key_phrases:
                text_lower = phrase["text"].lower()
                if text_lower not in unique_phrases:
                    unique_phrases[text_lower] = phrase
                else:
                    # Keep the one with higher importance
                    if phrase["importance"] > unique_phrases[text_lower]["importance"]:
                        unique_phrases[text_lower] = phrase

            # Sort by importance and return top phrases
            sorted_phrases = sorted(
                unique_phrases.values(), key=lambda x: x["importance"], reverse=True
            )

            return sorted_phrases[:max_phrases]

        except Exception as e:
            logger.warning(f"Key phrase extraction failed: {e}")
            return []

    def _calculate_phrase_importance(self, phrase: str, full_text: str) -> float:
        """Calculate importance score for a phrase"""

        # Factors that increase importance:
        # 1. Frequency in text
        # 2. Length of phrase (longer = more specific)
        # 3. Position in text (earlier = more important)
        # 4. Capitalization (proper nouns)

        phrase_lower = phrase.lower()
        full_text_lower = full_text.lower()

        # Frequency score
        frequency = full_text_lower.count(phrase_lower)
        frequency_score = min(frequency / 10.0, 1.0)  # Cap at 1.0

        # Length score (prefer longer phrases up to a point)
        length_score = min(len(phrase.split()) / 5.0, 1.0)

        # Position score (earlier in text = more important)
        first_occurrence = full_text_lower.find(phrase_lower)
        position_score = 1.0 - (first_occurrence / len(full_text))

        # Capitalization score
        capitalization_score = 0.5 if phrase[0].isupper() else 0.0

        # Combined score
        total_score = (
            frequency_score * 0.4
            + length_score * 0.3
            + position_score * 0.2
            + capitalization_score * 0.1
        )

        return total_score

    def get_text_statistics(self, text: str) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the text

        Args:
            text (str): Input text to analyze

        Returns:
            Dict containing various text statistics
        """

        if not text:
            return self._empty_stats()

        # Basic counts
        char_count = len(text)
        char_count_no_spaces = len(text.replace(" ", ""))

        # Word analysis
        words = self._tokenize_words(text)
        word_count = len(words)
        unique_words = len(set(word.lower() for word in words))

        # Sentence analysis
        sentences = self._tokenize_sentences(text)
        sentence_count = len(sentences)

        # Paragraph analysis
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        paragraph_count = len(paragraphs)

        # Calculate averages
        avg_words_per_sentence = (
            word_count / sentence_count if sentence_count > 0 else 0
        )
        avg_chars_per_word = char_count_no_spaces / word_count if word_count > 0 else 0
        avg_sentences_per_paragraph = (
            sentence_count / paragraph_count if paragraph_count > 0 else 0
        )

        # Readability analysis
        readability = self._calculate_readability(text, words, sentences)

        # Language detection
        language_info = self.detect_language(text)

        # Estimate reading time (average 200 words per minute)
        reading_time_minutes = max(1, round(word_count / 200))

        return {
            "character_count": char_count,
            "character_count_no_spaces": char_count_no_spaces,
            "word_count": word_count,
            "unique_word_count": unique_words,
            "sentence_count": sentence_count,
            "paragraph_count": paragraph_count,
            "vocabulary_richness": unique_words / word_count if word_count > 0 else 0,
            "average_words_per_sentence": round(avg_words_per_sentence, 1),
            "average_characters_per_word": round(avg_chars_per_word, 1),
            "average_sentences_per_paragraph": round(avg_sentences_per_paragraph, 1),
            "readability_score": readability,
            "language": language_info,
            "estimated_reading_time_minutes": reading_time_minutes,
            "text_complexity": self._classify_complexity(
                readability, avg_words_per_sentence
            ),
        }

    def _empty_stats(self) -> Dict[str, Any]:
        """Return empty statistics structure"""
        return {
            "character_count": 0,
            "character_count_no_spaces": 0,
            "word_count": 0,
            "unique_word_count": 0,
            "sentence_count": 0,
            "paragraph_count": 0,
            "vocabulary_richness": 0,
            "average_words_per_sentence": 0,
            "average_characters_per_word": 0,
            "average_sentences_per_paragraph": 0,
            "readability_score": 0,
            "language": {"code": "unknown", "name": "Unknown", "confidence": 0},
            "estimated_reading_time_minutes": 0,
            "text_complexity": "empty",
        }

    def _tokenize_words(self, text: str) -> List[str]:
        """Tokenize text into words"""
        if self.word_tokenize:
            try:
                return self.word_tokenize(text)
            except:
                pass

        # Fallback: simple word tokenization
        return re.findall(r"\b\w+\b", text.lower())

    def _tokenize_sentences(self, text: str) -> List[str]:
        """Tokenize text into sentences"""
        if self.sent_tokenize:
            try:
                return [s.strip() for s in self.sent_tokenize(text) if s.strip()]
            except:
                pass

        # Fallback: simple sentence splitting
        sentences = re.split(r"[.!?]+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _calculate_readability(
        self, text: str, words: List[str], sentences: List[str]
    ) -> float:
        """Calculate Flesch Reading Ease score"""

        if not words or not sentences:
            return 0

        try:
            # Count syllables (approximation)
            total_syllables = sum(self._count_syllables(word) for word in words)

            # Flesch Reading Ease formula
            # Score = 206.835 - (1.015 × ASL) - (84.6 × ASW)
            # ASL = Average Sentence Length (words per sentence)
            # ASW = Average Syllables per Word

            asl = len(words) / len(sentences)
            asw = total_syllables / len(words)

            score = 206.835 - (1.015 * asl) - (84.6 * asw)
            return max(0, min(100, score))  # Clamp between 0-100

        except Exception as e:
            logger.warning(f"Readability calculation failed: {e}")
            return 50  # Average readability

    def _count_syllables(self, word: str) -> int:
        """Estimate syllable count for a word"""
        word = word.lower()
        count = 0
        vowels = "aeiouy"

        if word[0] in vowels:
            count += 1

        for index in range(1, len(word)):
            if word[index] in vowels and word[index - 1] not in vowels:
                count += 1

        if word.endswith("e"):
            count -= 1

        if count == 0:
            count += 1

        return count

    def _classify_complexity(
        self, readability_score: float, avg_words_per_sentence: float
    ) -> str:
        """Classify text complexity based on readability metrics"""

        if readability_score >= 90:
            return "very_easy"
        elif readability_score >= 80:
            return "easy"
        elif readability_score >= 70:
            return "fairly_easy"
        elif readability_score >= 60:
            return "standard"
        elif readability_score >= 50:
            return "fairly_difficult"
        elif readability_score >= 30:
            return "difficult"
        else:
            return "very_difficult"

    # ========================
    # TEXT CHUNKING METHODS
    # ========================

    def split_into_chunks(
        self,
        text: str,
        max_chunk_size: int = 1000,
        overlap_size: int = 100,
        method: str = "smart",
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks optimized for AI processing

        Args:
            text (str): Input text to split
            max_chunk_size (int): Maximum characters per chunk
            overlap_size (int): Number of characters to overlap between chunks
            method (str): Chunking method ('smart', 'sentence', 'paragraph', 'simple')

        Returns:
            List of chunk dictionaries with text and metadata
        """

        if not text or len(text.strip()) <= max_chunk_size:
            return [
                {
                    "text": text.strip(),
                    "chunk_id": 0,
                    "start_pos": 0,
                    "end_pos": len(text),
                    "word_count": len(text.split()),
                    "method": method,
                }
            ]

        logger.info(f"Splitting text of {len(text)} characters using {method} method")

        if method == "smart":
            return self._smart_chunking(text, max_chunk_size, overlap_size)
        elif method == "sentence":
            return self._sentence_chunking(text, max_chunk_size, overlap_size)
        elif method == "paragraph":
            return self._paragraph_chunking(text, max_chunk_size, overlap_size)
        else:
            return self._simple_chunking(text, max_chunk_size, overlap_size)

    def _smart_chunking(
        self, text: str, max_size: int, overlap: int
    ) -> List[Dict[str, Any]]:
        """
        Smart chunking that tries to break at natural boundaries
        Priority: paragraphs > sentences > words
        """

        chunks = []
        current_pos = 0
        chunk_id = 0

        while current_pos < len(text):
            # Find the best chunk end position
            chunk_end = min(current_pos + max_size, len(text))

            if chunk_end < len(text):
                # Try to end at paragraph boundary
                para_end = text.rfind("\n\n", current_pos, chunk_end)
                if para_end > current_pos + max_size // 2:
                    chunk_end = para_end + 2
                else:
                    # Try to end at sentence boundary
                    sent_end = max(
                        text.rfind(". ", current_pos, chunk_end),
                        text.rfind("! ", current_pos, chunk_end),
                        text.rfind("? ", current_pos, chunk_end),
                    )
                    if sent_end > current_pos + max_size // 2:
                        chunk_end = sent_end + 2
                    else:
                        # Try to end at word boundary
                        word_end = text.rfind(" ", current_pos, chunk_end)
                        if word_end > current_pos + max_size // 2:
                            chunk_end = word_end

            # Extract chunk text
            chunk_text = text[current_pos:chunk_end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "chunk_id": chunk_id,
                        "start_pos": current_pos,
                        "end_pos": chunk_end,
                        "word_count": len(chunk_text.split()),
                        "method": "smart",
                    }
                )
                chunk_id += 1

            # Move to next position with overlap
            current_pos = max(chunk_end - overlap, current_pos + 1)

            # Avoid infinite loops
            if current_pos >= len(text):
                break

        logger.info(f"Created {len(chunks)} smart chunks")
        return chunks

    def _sentence_chunking(
        self, text: str, max_size: int, overlap: int
    ) -> List[Dict[str, Any]]:
        """Chunk text by sentences"""

        sentences = self._tokenize_sentences(text)
        chunks = []
        current_chunk = ""
        chunk_id = 0
        start_pos = 0

        for sentence in sentences:
            # Check if adding this sentence would exceed max size
            potential_chunk = (
                current_chunk + " " + sentence if current_chunk else sentence
            )

            if len(potential_chunk) <= max_size:
                current_chunk = potential_chunk
            else:
                # Save current chunk if it has content
                if current_chunk:
                    chunks.append(
                        {
                            "text": current_chunk.strip(),
                            "chunk_id": chunk_id,
                            "start_pos": start_pos,
                            "end_pos": start_pos + len(current_chunk),
                            "word_count": len(current_chunk.split()),
                            "method": "sentence",
                        }
                    )
                    chunk_id += 1
                    start_pos += len(current_chunk) - overlap

                # Start new chunk with current sentence
                current_chunk = sentence

        # Add final chunk
        if current_chunk:
            chunks.append(
                {
                    "text": current_chunk.strip(),
                    "chunk_id": chunk_id,
                    "start_pos": start_pos,
                    "end_pos": start_pos + len(current_chunk),
                    "word_count": len(current_chunk.split()),
                    "method": "sentence",
                }
            )

        logger.info(f"Created {len(chunks)} sentence-based chunks")
        return chunks

    def _paragraph_chunking(
        self, text: str, max_size: int, overlap: int
    ) -> List[Dict[str, Any]]:
        """Chunk text by paragraphs"""

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        current_chunk = ""
        chunk_id = 0
        start_pos = 0

        for paragraph in paragraphs:
            potential_chunk = (
                current_chunk + "\n\n" + paragraph if current_chunk else paragraph
            )

            if len(potential_chunk) <= max_size:
                current_chunk = potential_chunk
            else:
                # Save current chunk
                if current_chunk:
                    chunks.append(
                        {
                            "text": current_chunk.strip(),
                            "chunk_id": chunk_id,
                            "start_pos": start_pos,
                            "end_pos": start_pos + len(current_chunk),
                            "word_count": len(current_chunk.split()),
                            "method": "paragraph",
                        }
                    )
                    chunk_id += 1
                    start_pos += len(current_chunk) - overlap

                # Start new chunk
                current_chunk = paragraph

        # Add final chunk
        if current_chunk:
            chunks.append(
                {
                    "text": current_chunk.strip(),
                    "chunk_id": chunk_id,
                    "start_pos": start_pos,
                    "end_pos": start_pos + len(current_chunk),
                    "word_count": len(current_chunk.split()),
                    "method": "paragraph",
                }
            )

        logger.info(f"Created {len(chunks)} paragraph-based chunks")
        return chunks

    def _simple_chunking(
        self, text: str, max_size: int, overlap: int
    ) -> List[Dict[str, Any]]:
        """Simple character-based chunking"""

        chunks = []
        chunk_id = 0

        for i in range(0, len(text), max_size - overlap):
            chunk_text = text[i : i + max_size]

            if chunk_text.strip():
                chunks.append(
                    {
                        "text": chunk_text.strip(),
                        "chunk_id": chunk_id,
                        "start_pos": i,
                        "end_pos": min(i + max_size, len(text)),
                        "word_count": len(chunk_text.split()),
                        "method": "simple",
                    }
                )
                chunk_id += 1

        logger.info(f"Created {len(chunks)} simple chunks")
        return chunks

    # ========================
    # AI PREPARATION METHODS
    # ========================

    def prepare_for_summarization(
        self, text: str, target_model: str = "transformer"
    ) -> Dict[str, Any]:
        """
        Prepare text for AI summarization by cleaning, analyzing, and optimizing

        Args:
            text (str): Input text to prepare
            target_model (str): Target AI model type ('transformer', 'traditional')

        Returns:
            Dict containing prepared text and comprehensive metadata
        """

        logger.info(f"Preparing text for {target_model} summarization")

        # Step 1: Clean the text
        cleaned_text = self.clean_text(text, aggressive=False)

        if not cleaned_text:
            return self._empty_preparation_result()

        # Step 2: Get comprehensive statistics
        stats = self.get_text_statistics(cleaned_text)

        # Step 3: Extract key phrases
        key_phrases = self.extract_key_phrases(cleaned_text)

        # Step 4: Determine if chunking is needed
        needs_chunking = self._needs_chunking(cleaned_text, target_model)

        # Step 5: Create chunks if needed
        chunks = []
        if needs_chunking:
            chunk_size = self._get_optimal_chunk_size(target_model)
            overlap_size = min(100, chunk_size // 10)
            chunks = self.split_into_chunks(
                cleaned_text, chunk_size, overlap_size, "smart"
            )

        # Step 6: Optimize for target model
        optimized_text = self._optimize_for_model(cleaned_text, target_model)

        # Step 7: Generate recommendations
        recommendations = self._generate_processing_recommendations(stats, len(chunks))

        result = {
            "original_text": text,
            "cleaned_text": cleaned_text,
            "optimized_text": optimized_text,
            "statistics": stats,
            "key_phrases": key_phrases,
            "needs_chunking": needs_chunking,
            "chunks": chunks,
            "chunk_count": len(chunks),
            "target_model": target_model,
            "recommendations": recommendations,
            "processing_metadata": {
                "original_length": len(text),
                "cleaned_length": len(cleaned_text),
                "compression_ratio": len(cleaned_text) / len(text) if text else 0,
                "readiness_score": self._calculate_readiness_score(stats, chunks),
                "processing_timestamp": self._get_timestamp(),
            },
        }

        logger.info(
            f"Text preparation complete. Readiness score: {result['processing_metadata']['readiness_score']:.2f}"
        )
        return result

    def _empty_preparation_result(self) -> Dict[str, Any]:
        """Return empty preparation result for invalid input"""
        return {
            "original_text": "",
            "cleaned_text": "",
            "optimized_text": "",
            "statistics": self._empty_stats(),
            "key_phrases": [],
            "needs_chunking": False,
            "chunks": [],
            "chunk_count": 0,
            "target_model": "unknown",
            "recommendations": ["Text is empty or invalid"],
            "processing_metadata": {
                "original_length": 0,
                "cleaned_length": 0,
                "compression_ratio": 0,
                "readiness_score": 0.0,
                "processing_timestamp": self._get_timestamp(),
            },
        }

    def _needs_chunking(self, text: str, target_model: str) -> bool:
        """Determine if text needs to be chunked for the target model"""

        model_limits = {
            "transformer": 1024,  # Most transformer models have 1024 token limit
            "traditional": 10000,  # Traditional methods can handle larger texts
            "openai": 4000,  # GPT models have higher limits
        }

        max_length = model_limits.get(target_model, 1024)

        # Rough estimation: 1 token ≈ 4 characters for English text
        estimated_tokens = len(text) // 4

        return estimated_tokens > max_length

    def _get_optimal_chunk_size(self, target_model: str) -> int:
        """Get optimal chunk size for target model"""

        optimal_sizes = {
            "transformer": 800,  # Leave room for special tokens
            "traditional": 2000,  # Traditional methods are more flexible
            "openai": 3000,  # GPT models can handle larger chunks
        }

        return optimal_sizes.get(target_model, 800)

    def _optimize_for_model(self, text: str, target_model: str) -> str:
        """Apply model-specific optimizations"""

        optimized = text

        if target_model == "transformer":
            # Transformer models prefer cleaner, more structured text
            optimized = self.clean_text(text, aggressive=True)

        elif target_model == "traditional":
            # Traditional methods benefit from sentence structure
            optimized = self._ensure_sentence_endings(text)

        return optimized

    def _ensure_sentence_endings(self, text: str) -> str:
        """Ensure sentences end with proper punctuation"""

        # Add period to sentences that don't end with punctuation
        sentences = self._tokenize_sentences(text)
        fixed_sentences = []

        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and not sentence[-1] in ".!?":
                sentence += "."
            fixed_sentences.append(sentence)

        return " ".join(fixed_sentences)

    def _generate_processing_recommendations(
        self, stats: Dict[str, Any], chunk_count: int
    ) -> List[str]:
        """Generate recommendations for optimal processing"""

        recommendations = []

        # Text length recommendations
        if stats["word_count"] < 50:
            recommendations.append("Text is very short - summary may not be meaningful")
        elif stats["word_count"] > 10000:
            recommendations.append("Text is very long - consider processing in chunks")

        # Complexity recommendations
        complexity = stats.get("text_complexity", "standard")
        if complexity in ["very_difficult", "difficult"]:
            recommendations.append("Text is complex - AI summarization recommended")
        elif complexity in ["very_easy", "easy"]:
            recommendations.append("Text is simple - traditional methods may suffice")

        # Language recommendations
        if stats["language"]["code"] != "en":
            recommendations.append(
                f"Text is in {stats['language']['name']} - ensure model supports this language"
            )

        # Chunking recommendations
        if chunk_count > 5:
            recommendations.append(
                "Text requires many chunks - consider longer summary length"
            )
        elif chunk_count > 0:
            recommendations.append(
                "Text will be processed in chunks - summary will combine results"
            )

        # Reading time recommendations
        if stats["estimated_reading_time_minutes"] > 30:
            recommendations.append(
                "Text is lengthy - summary will significantly reduce reading time"
            )

        return recommendations if recommendations else ["Text is ready for processing"]

    def _calculate_readiness_score(
        self, stats: Dict[str, Any], chunks: List[Dict]
    ) -> float:
        """Calculate how ready the text is for AI processing (0-1 score)"""

        score = 1.0

        # Penalize very short texts
        if stats["word_count"] < 20:
            score -= 0.3

        # Penalize very long texts without chunking
        if stats["word_count"] > 2000 and not chunks:
            score -= 0.2

        # Reward good language detection confidence
        lang_confidence = stats["language"].get("confidence", 0.5)
        score = score * (0.7 + 0.3 * lang_confidence)

        # Penalize very low readability
        readability = stats.get("readability_score", 50)
        if readability < 20:
            score -= 0.1

        return max(0.0, min(1.0, score))

    def _get_timestamp(self) -> str:
        """Get current timestamp for metadata"""
        from datetime import datetime

        return datetime.now().isoformat()

    # ========================
    # UTILITY METHODS
    # ========================

    def get_processing_summary(self, preparation_result: Dict[str, Any]) -> str:
        """
        Generate a human-readable summary of text processing results

        Args:
            preparation_result: Result from prepare_for_summarization()

        Returns:
            String summary of processing results
        """

        stats = preparation_result["statistics"]
        meta = preparation_result["processing_metadata"]

        summary_parts = [
            f"📊 Processed {stats['word_count']:,} words in {stats['sentence_count']} sentences",
            f"🌍 Language: {stats['language']['name']}",
            f"📈 Complexity: {stats['text_complexity'].replace('_', ' ').title()}",
            f"⏱️ Reading time: ~{stats['estimated_reading_time_minutes']} minutes",
            f"🔧 Readiness score: {meta['readiness_score']:.1%}",
        ]

        if preparation_result["chunk_count"] > 0:
            summary_parts.append(
                f"✂️ Split into {preparation_result['chunk_count']} chunks"
            )

        if preparation_result["key_phrases"]:
            top_phrases = [kp["text"] for kp in preparation_result["key_phrases"][:3]]
            summary_parts.append(f"🔑 Key phrases: {', '.join(top_phrases)}")

        return "\n".join(summary_parts)
