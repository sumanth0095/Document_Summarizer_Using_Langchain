"""
Document Loader Module for Document Summarizer
Handles loading and text extraction from multiple file formats
"""

import os
import mimetypes
from pathlib import Path
from typing import Optional, Dict, Any, List
import logging

# Document processing imports
import PyPDF2
import pdfplumber
import fitz  # PyMuPDF
from docx import Document
import openpyxl
from pptx import Presentation
from bs4 import BeautifulSoup
import pandas as pd
from pathlib import Path


# Import our utilities
from .utils import setup_logging, get_env_var, format_file_size

# Set up logging
logger = setup_logging()


class DocumentLoader:
    """
    Universal document loader supporting multiple file formats

    This class can extract text content from various document types including:
    - PDF files (.pdf)
    - Word documents (.docx)
    - Excel spreadsheets (.xlsx)
    - PowerPoint presentations (.pptx)
    - HTML files (.html)
    - Plain text files (.txt)
    - Markdown files (.md)
    """

    def __init__(self):
        """Initialize the DocumentLoader with supported formats"""

        # Map file extensions to their corresponding loader methods
        self.supported_formats = {
            ".pdf": self._load_pdf,
            ".docx": self._load_docx,
            ".txt": self._load_text,
            ".xlsx": self._load_excel,
            ".pptx": self._load_powerpoint,
            ".html": self._load_html,
            ".md": self._load_markdown,
        }

        logger.info(
            "DocumentLoader initialized with support for: "
            + ", ".join(self.supported_formats.keys())
        )

    def load_document(self, file_path: str) -> Dict[str, Any]:
        """
        Main method to load any supported document and extract text

        Args:
            file_path (str): Path to the document file

        Returns:
            Dict[str, Any]: Dictionary containing:
                - 'text': Extracted text content
                - 'metadata': File information and extraction details
                - 'success': Whether extraction was successful
                - 'error': Error message if extraction failed
        """

        try:
            # Validate file exists
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

            # Get file extension
            file_extension = Path(file_path).suffix.lower()

            # Check if file format is supported
            if file_extension not in self.supported_formats:
                raise ValueError(f"Unsupported file format: {file_extension}")

            # Get file information
            file_info = self._get_file_info(file_path)

            logger.info(
                f"Loading document: {file_info['name']} ({file_info['size_formatted']})"
            )

            # Load document using appropriate method
            loader_method = self.supported_formats[file_extension]
            extraction_result = loader_method(file_path)

            # Combine extraction result with metadata
            result = {
                "text": extraction_result.get("text", ""),
                "success": True,
                "error": None,
                "metadata": {
                    **file_info,
                    **extraction_result.get("stats", {}),
                    "extraction_method": self._get_method_name(file_extension),
                    "extraction_success": True,
                },
            }

            # Validate extracted text
            if not result["text"] or len(result["text"].strip()) < 10:
                logger.warning(f"Very little text extracted from {file_info['name']}")
                result["metadata"][
                    "warning"
                ] = "Very little text was extracted from this document"

            logger.info(
                f"Successfully extracted {len(result['text'])} characters from {file_info['name']}"
            )
            return result

        except Exception as e:
            error_msg = f"Error loading document {file_path}: {str(e)}"
            logger.error(error_msg)

            return {
                "text": "",
                "success": False,
                "error": error_msg,
                "metadata": {
                    "file_name": (
                        Path(file_path).name if os.path.exists(file_path) else "Unknown"
                    ),
                    "extraction_success": False,
                    "error_type": type(e).__name__,
                },
            }

    def _get_file_info(self, file_path: str) -> Dict[str, Any]:
        """Get file information and metadata"""

        file_stats = os.stat(file_path)
        file_path_obj = Path(file_path)  # ← FIX: Create Path object

        return {
            "name": file_path_obj.name,  # ← FIX: Use file_path_obj.name
            "path": file_path,
            "size": file_stats.st_size,
            "size_formatted": self._format_file_size(file_stats.st_size),
            "extension": file_path_obj.suffix.lower(),
            "created": file_stats.st_ctime,
            "modified": file_stats.st_mtime,
        }

    def _get_method_name(self, file_extension: str) -> str:
        """Get human-readable extraction method name"""

        method_names = {
            ".pdf": "PDF Text Extractor",
            ".docx": "Word Document Parser",
            ".txt": "Plain Text Reader",
            ".xlsx": "Excel Data Processor",
            ".pptx": "PowerPoint Text Extractor",
            ".html": "HTML Content Parser",
            ".md": "Markdown Reader",
        }

        return method_names.get(file_extension, "Unknown Method")

    # ========================
    # PDF LOADING METHODS
    # ========================

    def _load_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from PDF files using multiple methods for best results

        Args:
            file_path (str): Path to PDF file

        Returns:
            Dict containing extracted text and statistics
        """

        text_content = ""
        extraction_method = "unknown"

        try:
            # Method 1: Try pdfplumber first (best for complex layouts)
            logger.debug("Attempting PDF extraction with pdfplumber...")

            with pdfplumber.open(file_path) as pdf:
                pages_text = []
                for page_num, page in enumerate(pdf.pages, 1):
                    page_text = page.extract_text()
                    if page_text:
                        pages_text.append(page_text)
                        logger.debug(f"Extracted text from page {page_num}")

                if pages_text:
                    text_content = "\n".join(pages_text)
                    extraction_method = "pdfplumber"

            # Method 2: Fallback to PyMuPDF if pdfplumber didn't work well
            if not text_content.strip() or len(text_content.strip()) < 50:
                logger.debug("pdfplumber extraction insufficient, trying PyMuPDF...")

                doc = fitz.open(file_path)
                pages_text = []
                for page_num in range(doc.page_count):
                    page = doc.load_page(page_num)
                    page_text = page.get_text()
                    if page_text:
                        pages_text.append(page_text)

                if pages_text:
                    text_content = "\n".join(pages_text)
                    extraction_method = "PyMuPDF"

                doc.close()

            # Method 3: Final fallback to PyPDF2
            if not text_content.strip() or len(text_content.strip()) < 50:
                logger.debug("PyMuPDF extraction insufficient, trying PyPDF2...")

                with open(file_path, "rb") as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    pages_text = []

                    for page_num, page in enumerate(pdf_reader.pages):
                        page_text = page.extract_text()
                        if page_text:
                            pages_text.append(page_text)

                    if pages_text:
                        text_content = "\n".join(pages_text)
                        extraction_method = "PyPDF2"

            # Calculate statistics
            pages_processed = len([p for p in text_content.split("\n") if p.strip()])

            return {
                "text": text_content.strip(),
                "stats": {
                    "pages_processed": pages_processed,
                    "extraction_method_used": extraction_method,
                    "character_count": len(text_content),
                    "word_count": len(text_content.split()) if text_content else 0,
                },
            }

        except Exception as e:
            logger.error(f"PDF extraction failed: {str(e)}")
            raise Exception(f"Unable to extract text from PDF: {str(e)}")

    # ========================
    # WORD DOCUMENT METHODS
    # ========================

    def _load_docx(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from Word documents (.docx)

        Args:
            file_path (str): Path to Word document

        Returns:
            Dict containing extracted text and statistics
        """

        try:
            doc = Document(file_path)
            text_content = []

            # Extract text from paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content.append(paragraph.text)

            # Extract text from tables (if any)
            table_content = []
            for table in doc.tables:
                for row in table.rows:
                    row_data = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_data.append(cell.text.strip())
                    if row_data:
                        table_content.append(" | ".join(row_data))

            # Combine paragraph and table content
            full_text = "\n".join(text_content)
            if table_content:
                full_text += "\n\nTables:\n" + "\n".join(table_content)

            return {
                "text": full_text,
                "stats": {
                    "paragraphs": len(text_content),
                    "tables": len(doc.tables),
                    "character_count": len(full_text),
                    "word_count": len(full_text.split()) if full_text else 0,
                },
            }

        except Exception as e:
            logger.error(f"Word document extraction failed: {str(e)}")
            raise Exception(f"Unable to extract text from Word document: {str(e)}")

    # ========================
    # EXCEL METHODS
    # ========================

    def _load_excel(self, file_path: str) -> Dict[str, Any]:
        """
        Extract data from Excel files and convert to text representation

        Args:
            file_path (str): Path to Excel file

        Returns:
            Dict containing text representation and statistics
        """

        try:
            # Read Excel file
            df = pd.read_excel(file_path, sheet_name=None)  # Read all sheets

            text_content = []
            total_rows = 0
            total_columns = 0

            # Process each sheet
            for sheet_name, sheet_df in df.items():
                text_content.append(f"=== Sheet: {sheet_name} ===")
                text_content.append(
                    f"Columns: {', '.join(sheet_df.columns.astype(str))}"
                )
                text_content.append(f"Number of rows: {len(sheet_df)}")
                text_content.append("")

                # Add sample data (first 10 rows)
                if not sheet_df.empty:
                    text_content.append("Sample data:")
                    sample_data = sheet_df.head(10).to_string(index=False)
                    text_content.append(sample_data)

                text_content.append("")

                total_rows += len(sheet_df)
                total_columns += len(sheet_df.columns)

            full_text = "\n".join(text_content)

            return {
                "text": full_text,
                "stats": {
                    "sheets": len(df),
                    "total_rows": total_rows,
                    "total_columns": total_columns,
                    "character_count": len(full_text),
                    "word_count": len(full_text.split()),
                },
            }

        except Exception as e:
            logger.error(f"Excel extraction failed: {str(e)}")
            raise Exception(f"Unable to extract data from Excel file: {str(e)}")

    # ========================
    # POWERPOINT METHODS
    # ========================

    def _load_powerpoint(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from PowerPoint presentations (.pptx)

        Args:
            file_path (str): Path to PowerPoint file

        Returns:
            Dict containing extracted text and statistics
        """

        try:
            prs = Presentation(file_path)
            text_content = []

            for slide_num, slide in enumerate(prs.slides, 1):
                text_content.append(f"=== Slide {slide_num} ===")

                slide_text = []
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        slide_text.append(shape.text.strip())

                if slide_text:
                    text_content.extend(slide_text)
                else:
                    text_content.append("(No text content)")

                text_content.append("")  # Empty line between slides

            full_text = "\n".join(text_content)

            return {
                "text": full_text,
                "stats": {
                    "slides": len(prs.slides),
                    "character_count": len(full_text),
                    "word_count": len(full_text.split()),
                },
            }

        except Exception as e:
            logger.error(f"PowerPoint extraction failed: {str(e)}")
            raise Exception(f"Unable to extract text from PowerPoint: {str(e)}")

    # ========================
    # HTML METHODS
    # ========================

    def _load_html(self, file_path: str) -> Dict[str, Any]:
        """
        Extract text from HTML files

        Args:
            file_path (str): Path to HTML file

        Returns:
            Dict containing extracted text and statistics
        """

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                content = file.read()

            # Parse HTML and extract text
            soup = BeautifulSoup(content, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            # Get text content
            text_content = soup.get_text()

            # Clean up whitespace
            lines = (line.strip() for line in text_content.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text_content = " ".join(chunk for chunk in chunks if chunk)

            return {
                "text": text_content,
                "stats": {
                    "html_tags": len(soup.find_all()),
                    "character_count": len(text_content),
                    "word_count": len(text_content.split()),
                },
            }

        except Exception as e:
            logger.error(f"HTML extraction failed: {str(e)}")
            raise Exception(f"Unable to extract text from HTML file: {str(e)}")

    # ========================
    # TEXT FILE METHODS
    # ========================

    def _load_text(self, file_path: str) -> Dict[str, Any]:
        """
        Load plain text files

        Args:
            file_path (str): Path to text file

        Returns:
            Dict containing text content and statistics
        """

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                content = file.read()

            return {
                "text": content,
                "stats": {
                    "lines": len(content.splitlines()),
                    "character_count": len(content),
                    "word_count": len(content.split()),
                },
            }

        except Exception as e:
            logger.error(f"Text file extraction failed: {str(e)}")
            raise Exception(f"Unable to read text file: {str(e)}")

    # ========================
    # MARKDOWN METHODS
    # ========================

    def _load_markdown(self, file_path: str) -> Dict[str, Any]:
        """
        Load Markdown files

        Args:
            file_path (str): Path to Markdown file

        Returns:
            Dict containing text content and statistics
        """

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                content = file.read()

            # Count markdown elements
            headers = content.count("#")
            links = content.count("[")
            code_blocks = content.count("```")

            return {
                "text": content,
                "stats": {
                    "lines": len(content.splitlines()),
                    "headers": headers,
                    "links": links,
                    "code_blocks": code_blocks
                    // 2,  # Divide by 2 since ``` appears twice per block
                    "character_count": len(content),
                    "word_count": len(content.split()),
                },
            }

        except Exception as e:
            logger.error(f"Markdown extraction failed: {str(e)}")
            raise Exception(f"Unable to read Markdown file: {str(e)}")

    # ========================
    # UTILITY METHODS
    # ========================

    def get_supported_formats(self) -> List[str]:
        """
        Get list of supported file formats

        Returns:
            List[str]: List of supported file extensions
        """
        return list(self.supported_formats.keys())

    def is_supported_format(self, file_path: str) -> bool:
        """
        Check if file format is supported

        Args:
            file_path (str): Path to file

        Returns:
            bool: True if format is supported
        """
        file_extension = Path(file_path).suffix.lower()
        return file_extension in self.supported_formats

    def get_format_description(self, file_extension: str) -> str:
        """
        Get description of what file format contains

        Args:
            file_extension (str): File extension (e.g., '.pdf')

        Returns:
            str: Description of file format
        """
        descriptions = {
            ".pdf": "Portable Document Format - documents, reports, books",
            ".docx": "Microsoft Word - text documents, letters, articles",
            ".txt": "Plain Text - simple text files, notes, code",
            ".xlsx": "Microsoft Excel - spreadsheets, data tables, calculations",
            ".pptx": "Microsoft PowerPoint - presentations, slides",
            ".html": "HTML - web pages, formatted text with markup",
            ".md": "Markdown - formatted text with simple markup syntax",
        }

        return descriptions.get(file_extension.lower(), "Unknown file format")

    def _format_file_size(self, size_bytes: int) -> str:
        """Format file size in human readable format"""

        if size_bytes == 0:
            return "0 B"

        size_names = ["B", "KB", "MB", "GB", "TB"]
        import math

        i = int(math.floor(math.log(size_bytes, 1024)))
        p = math.pow(1024, i)
        s = round(size_bytes / p, 2)

        return f"{s} {size_names[i]}"
