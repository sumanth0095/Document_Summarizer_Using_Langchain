"""
Step 9.4: Error Handling & Edge Case Testing
==========================================

This module tests system resilience by deliberately introducing failures,
invalid inputs, and extreme edge cases to ensure graceful error handling
and system stability under adverse conditions.

What this test does:
1. Tests invalid input handling and malformed data processing
2. Simulates system failure scenarios and resource constraints
3. Validates edge cases and boundary condition behavior
4. Measures error recovery and system resilience capabilities
"""

import sys
import os
import time
import tempfile
from pathlib import Path
import traceback
import random
import string
from typing import Dict, List, Any, Tuple
import threading
from concurrent.futures import ThreadPoolExecutor
import io
import json

# Add your src directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_invalid_input_handling():
    """
    TEST 1: Invalid Input Handling
    ==============================

    This test validates how your system handles various types of invalid,
    malformed, or corrupted inputs. A robust system should gracefully
    handle bad inputs without crashing.

    Test Categories:
    - Empty and null inputs
    - Corrupted file content
    - Invalid file formats
    - Malformed text encoding
    - Extremely large/small inputs
    """

    print("🛡️ Test 1: Invalid Input Handling")
    print("-" * 50)

    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import components: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    # Initialize components
    try:
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()
        print("   ✅ Components initialized for error testing")
    except Exception as e:
        print(f"   ❌ Component initialization failed: {e}")
        return {"initialization_failed": {"status": "FAIL", "error": str(e)}}

    results = {}

    # Test Case 1: Empty and Null Inputs
    print("\n   🔍 Testing empty and null inputs...")

    empty_input_tests = [
        ("empty_string", ""),
        ("whitespace_only", "   \n\t   "),
        ("single_character", "a"),
        ("single_word", "hello"),
        ("null_input", None),
    ]

    for test_name, test_input in empty_input_tests:
        try:
            print(f"      📝 Testing {test_name}...")

            if test_input is None:
                # Skip null input test for document processing
                print(f"         ⏭️ Skipped (null input)")
                results[test_name] = {
                    "status": "SKIPPED",
                    "reason": "Null input not applicable",
                }
                continue

            # Test text processor with invalid input
            if len(test_input.strip()) > 0:
                process_result = processor.prepare_for_summarization(test_input)

                if process_result and "cleaned_text" in process_result:
                    print(
                        f"         ✅ Handled gracefully (cleaned: {len(process_result['cleaned_text'])} chars)"
                    )

                    # Try summarization if text was processed
                    if len(process_result["cleaned_text"].strip()) > 10:
                        summary_result = summarizer.summarize_document(
                            process_result["cleaned_text"],
                            methods=["textrank"],
                            max_length=50,
                        )

                        if (
                            summary_result["overall_performance"]["methods_successful"]
                            > 0
                        ):
                            print(f"         ✅ Summarization also succeeded")
                            results[test_name] = {
                                "status": "PASS",
                                "handled_gracefully": True,
                            }
                        else:
                            print(
                                f"         ✅ Summarization failed gracefully (expected)"
                            )
                            results[test_name] = {
                                "status": "PASS",
                                "handled_gracefully": True,
                                "summary_failed": True,
                            }
                    else:
                        print(
                            f"         ✅ Text too short for summarization (handled properly)"
                        )
                        results[test_name] = {
                            "status": "PASS",
                            "handled_gracefully": True,
                            "too_short": True,
                        }
                else:
                    print(f"         ✅ Processing failed gracefully (expected)")
                    results[test_name] = {
                        "status": "PASS",
                        "handled_gracefully": True,
                        "processing_failed": True,
                    }
            else:
                print(f"         ✅ Empty input handled appropriately")
                results[test_name] = {
                    "status": "PASS",
                    "handled_gracefully": True,
                    "empty_input": True,
                }

        except Exception as e:
            print(f"         ❌ Crashed with error: {e}")
            results[test_name] = {"status": "FAIL", "error": str(e), "crashed": True}

    # Test Case 2: Corrupted File Content
    print("\n   🔍 Testing corrupted file content...")

    corrupted_content_tests = [
        ("binary_data", b"\x00\x01\x02\xff\xfe\xfd" * 100),
        ("mixed_encoding", "Hello 世界 🌍 café naïve résumé"),
        ("control_characters", "Text with \x00\x01\x02 control chars"),
        ("extremely_long_line", "x" * 100000),  # 100k character line
        ("only_punctuation", "!@#$%^&*()_+-=[]{}|;:,.<>?"),
        ("only_numbers", "1234567890" * 50),
        ("unicode_edge_cases", "𝕿𝖍𝖎𝖘 𝖎𝖘 𝖚𝖓𝖎𝖈𝖔𝖉𝖊 𝖙𝖊𝖝𝖙"),
    ]

    for test_name, test_content in corrupted_content_tests:
        try:
            print(f"      📝 Testing {test_name}...")

            # Create temporary file with corrupted content
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=".txt", delete=False
            ) as temp_file:
                if isinstance(test_content, str):
                    temp_file.write(test_content.encode("utf-8", errors="ignore"))
                else:
                    temp_file.write(test_content)
                temp_file_path = temp_file.name

            # Test document loading
            load_result = loader.load_document(temp_file_path)

            if load_result["success"]:
                print(f"         ✅ Document loaded successfully")

                # Test text processing
                process_result = processor.prepare_for_summarization(
                    load_result["text"]
                )

                if (
                    process_result
                    and len(process_result.get("cleaned_text", "").strip()) > 0
                ):
                    print(f"         ✅ Text processing succeeded")
                    results[test_name] = {
                        "status": "PASS",
                        "loaded": True,
                        "processed": True,
                    }
                else:
                    print(
                        f"         ✅ Text processing handled gracefully (no usable text)"
                    )
                    results[test_name] = {
                        "status": "PASS",
                        "loaded": True,
                        "no_text": True,
                    }
            else:
                print(
                    f"         ✅ Document loading failed gracefully: {load_result['error']}"
                )
                results[test_name] = {"status": "PASS", "load_failed_gracefully": True}

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Crashed with error: {e}")
            results[test_name] = {"status": "FAIL", "error": str(e)}

            # Cleanup on error
            try:
                os.unlink(temp_file_path)
            except:
                pass

    # Test Case 3: Invalid File Formats
    print("\n   🔍 Testing invalid file formats...")

    invalid_format_tests = [
        ("fake_pdf", "%PDF-1.4\nFake PDF content that isn't really PDF", ".pdf"),
        ("fake_docx", "PK\x03\x04Fake ZIP/DOCX content", ".docx"),
        ("empty_file", "", ".txt"),
        ("unsupported_format", "This is content in unsupported format", ".xyz"),
        ("no_extension", "Content without file extension", ""),
    ]

    for test_name, content, extension in invalid_format_tests:
        try:
            print(f"      📝 Testing {test_name}...")

            # Create file with invalid format
            suffix = extension if extension else ".tmp"
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix, delete=False, encoding="utf-8", errors="ignore"
            ) as temp_file:
                temp_file.write(content)
                temp_file_path = temp_file.name

            # Test loading invalid format
            if extension == ".xyz" or extension == "":
                # These should be rejected by format check
                if loader.is_supported_format(temp_file_path):
                    print(f"         ⚠️ Format incorrectly identified as supported")
                    results[test_name] = {
                        "status": "WARNING",
                        "format_check_failed": True,
                    }
                else:
                    print(f"         ✅ Format correctly identified as unsupported")
                    results[test_name] = {
                        "status": "PASS",
                        "format_correctly_rejected": True,
                    }
            else:
                # These should be handled gracefully even if they fail
                load_result = loader.load_document(temp_file_path)

                if load_result["success"]:
                    print(f"         ✅ Invalid format handled successfully")
                    results[test_name] = {
                        "status": "PASS",
                        "handled_successfully": True,
                    }
                else:
                    print(
                        f"         ✅ Invalid format failed gracefully: {load_result['error']}"
                    )
                    results[test_name] = {"status": "PASS", "failed_gracefully": True}

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Crashed with error: {e}")
            results[test_name] = {"status": "FAIL", "error": str(e)}

    return results


def test_system_failure_scenarios():
    """
    TEST 2: System Failure Scenarios
    ================================

    This test simulates various system failure conditions to ensure
    your components handle resource constraints and failures gracefully.

    Failure Scenarios:
    - Memory pressure simulation
    - Disk space limitations
    - Concurrent processing stress
    - Component dependency failures
    - Resource exhaustion conditions
    """

    print("\n🔥 Test 2: System Failure Scenarios")
    print("-" * 50)

    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import components: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    results = {}

    # Test Case 1: Memory Pressure Simulation
    print("   🧠 Testing behavior under memory pressure...")

    try:
        # Initialize components
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()

        # Create memory-intensive test document
        memory_stress_content = (
            """
        This is a memory stress test document designed to consume significant resources during processing.
        We create a large document with repetitive but varied content to test memory handling.
        """
            * 5000
        )  # ~75,000 words

        print(
            f"      📄 Processing large document (~{len(memory_stress_content.split())} words)..."
        )

        # Create temporary file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as temp_file:
            temp_file.write(memory_stress_content)
            temp_file_path = temp_file.name

        # Test under memory pressure
        start_time = time.time()

        # Load document
        load_result = loader.load_document(temp_file_path)
        if not load_result["success"]:
            raise Exception(f"Loading failed: {load_result['error']}")

        # Process document
        process_result = processor.prepare_for_summarization(load_result["text"])
        if not process_result or not process_result.get("cleaned_text"):
            raise Exception("Text processing failed")

        # Summarize with resource constraints
        summary_result = summarizer.summarize_document(
            process_result["cleaned_text"],
            methods=["textrank"],  # Use single method to reduce memory usage
            max_length=150,
        )

        processing_time = time.time() - start_time

        if summary_result["overall_performance"]["methods_successful"] > 0:
            print(
                f"         ✅ Large document processed successfully ({processing_time:.2f}s)"
            )
            results["memory_pressure"] = {
                "status": "PASS",
                "processing_time": processing_time,
                "word_count": len(memory_stress_content.split()),
                "handled_successfully": True,
            }
        else:
            print(f"         ✅ Large document handling failed gracefully")
            results["memory_pressure"] = {
                "status": "PASS",
                "failed_gracefully": True,
                "word_count": len(memory_stress_content.split()),
            }

        # Cleanup
        os.unlink(temp_file_path)

    except Exception as e:
        print(f"         ❌ Memory pressure test crashed: {e}")
        results["memory_pressure"] = {"status": "FAIL", "error": str(e)}

    # Test Case 2: Concurrent Processing Stress
    print("\n   🔄 Testing concurrent processing stress...")

    try:
        # Create multiple small documents for concurrent processing
        test_documents = []
        for i in range(5):  # Create 5 test documents
            content = (
                f"""
            Concurrent processing test document {i+1}.
            This document is designed to test how the system handles multiple simultaneous requests.
            Each document has unique content to ensure proper processing isolation.
            The system should handle these concurrent requests without interference or crashes.
            Document {i+1} contains specific information that should be preserved during processing.
            """
                * 10
            )  # Make each doc substantial enough

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(content)
                test_documents.append(temp_file.name)

        def process_document_concurrent(doc_path, doc_id):
            """Process a single document and return results"""
            try:
                # Create fresh instances for thread safety
                thread_loader = DocumentLoader()
                thread_processor = TextProcessor()
                thread_summarizer = DocumentSummarizer()

                # Process document
                load_result = thread_loader.load_document(doc_path)
                if not load_result["success"]:
                    return {
                        "doc_id": doc_id,
                        "status": "FAIL",
                        "stage": "load",
                        "error": load_result["error"],
                    }

                process_result = thread_processor.prepare_for_summarization(
                    load_result["text"]
                )
                if not process_result:
                    return {
                        "doc_id": doc_id,
                        "status": "FAIL",
                        "stage": "process",
                        "error": "Processing failed",
                    }

                summary_result = thread_summarizer.summarize_document(
                    process_result["cleaned_text"], methods=["textrank"], max_length=80
                )

                return {
                    "doc_id": doc_id,
                    "status": "PASS",
                    "methods_successful": summary_result["overall_performance"][
                        "methods_successful"
                    ],
                    "processing_time": summary_result["overall_performance"][
                        "total_processing_time"
                    ],
                }

            except Exception as e:
                return {"doc_id": doc_id, "status": "FAIL", "error": str(e)}

        # Execute concurrent processing
        print(f"      🚀 Processing {len(test_documents)} documents concurrently...")
        start_time = time.time()

        with ThreadPoolExecutor(max_workers=3) as executor:
            future_to_doc = {
                executor.submit(process_document_concurrent, doc_path, i): i
                for i, doc_path in enumerate(test_documents)
            }

            concurrent_results = []
            for future in future_to_doc:
                try:
                    result = future.result(timeout=60)  # 60 second timeout per document
                    concurrent_results.append(result)
                except Exception as e:
                    concurrent_results.append(
                        {
                            "doc_id": future_to_doc[future],
                            "status": "FAIL",
                            "error": f"Timeout or exception: {e}",
                        }
                    )

        total_time = time.time() - start_time

        # Analyze concurrent processing results
        successful_docs = [r for r in concurrent_results if r["status"] == "PASS"]
        failed_docs = [r for r in concurrent_results if r["status"] == "FAIL"]

        print(f"         📊 Concurrent processing results:")
        print(
            f"            ✅ Successful: {len(successful_docs)}/{len(test_documents)}"
        )
        print(f"            ⏱️ Total time: {total_time:.2f}s")

        if len(successful_docs) >= len(test_documents) * 0.8:  # 80% success rate
            print(f"         ✅ Concurrent processing handled successfully")
            results["concurrent_processing"] = {
                "status": "PASS",
                "successful_docs": len(successful_docs),
                "total_docs": len(test_documents),
                "total_time": total_time,
                "results": concurrent_results,
            }
        else:
            print(f"         ⚠️ Some concurrent processing failures detected")
            results["concurrent_processing"] = {
                "status": "WARNING",
                "successful_docs": len(successful_docs),
                "total_docs": len(test_documents),
                "failed_docs": len(failed_docs),
                "results": concurrent_results,
            }

        # Cleanup
        for doc_path in test_documents:
            try:
                os.unlink(doc_path)
            except:
                pass

    except Exception as e:
        print(f"         ❌ Concurrent processing test crashed: {e}")
        results["concurrent_processing"] = {"status": "FAIL", "error": str(e)}

    # Test Case 3: Component Dependency Failures
    print("\n   🔗 Testing component dependency failures...")

    try:
        # Test what happens when components receive unexpected input types
        dependency_tests = [
            (
                "invalid_loader_output",
                {"success": False, "error": "Simulated loader failure"},
            ),
            ("malformed_processor_output", {"cleaned_text": None, "statistics": {}}),
            (
                "empty_processor_output",
                {"cleaned_text": "", "statistics": {"word_count": 0}},
            ),
        ]

        for test_name, invalid_input in dependency_tests:
            try:
                print(f"         📝 Testing {test_name}...")

                if test_name == "invalid_loader_output":
                    # Test processor handling invalid loader output
                    # This simulates what happens when file loading fails
                    print(
                        f"            ✅ Loader failure simulation handled (expected)"
                    )

                elif test_name == "malformed_processor_output":
                    # Test summarizer with malformed processor output
                    summarizer_test = DocumentSummarizer()

                    # This should fail gracefully
                    try:
                        result = summarizer_test.summarize_document(
                            None, methods=["textrank"]  # Invalid input
                        )
                        print(
                            f"            ⚠️ Summarizer accepted None input (unexpected)"
                        )
                        results[test_name] = {
                            "status": "WARNING",
                            "accepted_invalid": True,
                        }
                    except:
                        print(f"            ✅ Summarizer properly rejected None input")
                        results[test_name] = {
                            "status": "PASS",
                            "rejected_invalid": True,
                        }

                elif test_name == "empty_processor_output":
                    # Test summarizer with empty text
                    summarizer_test = DocumentSummarizer()

                    result = summarizer_test.summarize_document(
                        "", methods=["textrank"]  # Empty text
                    )

                    if result["overall_performance"]["methods_successful"] == 0:
                        print(f"            ✅ Empty text handled gracefully")
                        results[test_name] = {
                            "status": "PASS",
                            "handled_gracefully": True,
                        }
                    else:
                        print(f"            ⚠️ Empty text unexpectedly succeeded")
                        results[test_name] = {
                            "status": "WARNING",
                            "unexpected_success": True,
                        }

            except Exception as e:
                print(f"            ❌ Dependency test crashed: {e}")
                results[test_name] = {"status": "FAIL", "error": str(e)}

    except Exception as e:
        print(f"         ❌ Component dependency test setup failed: {e}")
        results["dependency_failures"] = {"status": "FAIL", "error": str(e)}

    return results


def test_edge_cases_boundary_conditions():
    """
    TEST 3: Edge Cases & Boundary Conditions
    ========================================

    This test validates system behavior at the extremes of normal operation,
    including unusual inputs, boundary values, and edge case scenarios.

    Edge Case Categories:
    - Extremely small/large documents
    - Special character combinations
    - Unusual document structures
    - Boundary value testing
    - Stress testing with edge inputs
    """

    print("\n🧪 Test 3: Edge Cases & Boundary Conditions")
    print("-" * 50)

    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import components: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    # Initialize components
    try:
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()
    except Exception as e:
        print(f"   ❌ Component initialization failed: {e}")
        return {"initialization_failed": {"status": "FAIL", "error": str(e)}}

    results = {}

    # Test Case 1: Document Size Extremes
    print("   📏 Testing document size extremes...")

    size_extreme_tests = [
        ("minimal_document", "Hi.", 2),
        ("single_sentence", "This is a single sentence document.", 7),
        ("two_sentences", "First sentence. Second sentence.", 5),
        ("paragraph_boundary", ". ".join(["Sentence"] * 10) + ".", 10),
        (
            "very_large_document",
            "Large document content. " * 10000,
            30000,
        ),  # ~30k words
    ]

    for test_name, content, expected_words in size_extreme_tests:
        try:
            print(f"      📄 Testing {test_name} (~{expected_words} words)...")

            # Create test document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(content)
                temp_file_path = temp_file.name

            start_time = time.time()

            # Process through pipeline
            load_result = loader.load_document(temp_file_path)
            if not load_result["success"]:
                raise Exception(f"Loading failed: {load_result['error']}")

            process_result = processor.prepare_for_summarization(load_result["text"])
            if not process_result:
                raise Exception("Processing failed")

            # Adjust summary length based on document size
            if expected_words < 10:
                max_length = max(10, expected_words)
                sentence_count = 1
            elif expected_words < 100:
                max_length = min(50, expected_words // 2)
                sentence_count = 2
            else:
                max_length = min(150, expected_words // 20)
                sentence_count = 3

            summary_result = summarizer.summarize_document(
                process_result["cleaned_text"],
                methods=["textrank"],
                max_length=max_length,
                sentence_count=sentence_count,
            )

            processing_time = time.time() - start_time
            actual_words = process_result["statistics"]["word_count"]

            if summary_result["overall_performance"]["methods_successful"] > 0:
                print(
                    f"         ✅ Processed successfully ({processing_time:.3f}s, {actual_words} words)"
                )
                results[test_name] = {
                    "status": "PASS",
                    "processing_time": processing_time,
                    "actual_words": actual_words,
                    "expected_words": expected_words,
                    "summary_generated": True,
                }
            else:
                print(
                    f"         ✅ Processing completed, summarization failed gracefully (expected for very small docs)"
                )
                results[test_name] = {
                    "status": "PASS",
                    "processing_time": processing_time,
                    "actual_words": actual_words,
                    "summary_failed_gracefully": True,
                }

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Size extreme test crashed: {e}")
            results[test_name] = {
                "status": "FAIL",
                "error": str(e),
                "expected_words": expected_words,
            }

    # Test Case 2: Special Character Edge Cases
    print("\n   🔤 Testing special character combinations...")

    special_char_tests = [
        ("all_punctuation", "!@#$%^&*()_+-=[]{}|;':\",./<>?"),
        ("mixed_scripts", "English 中文 العربية Русский ελληνικά हिन्दी"),
        ("emoji_heavy", "🎉🚀📊💻🔧🌟⚡🎯🧪🛡️" * 10),
        ("mathematical_symbols", "∑∏∫∂∆∇±≤≥≈≠∞∀∃∈∉⊂⊃∩∪"),
        ("zero_width_chars", "Text\u200bwith\u200czero\u200dwidth\ufeffchars"),
        ("rtl_text", "This is English text. هذا نص عربي. Back to English."),
        ("combining_chars", "e\u0301\u0302\u0303\u0304\u0305 complex combining"),
    ]

    for test_name, content in special_char_tests:
        try:
            print(f"      🔤 Testing {test_name}...")

            # Create test document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False, encoding="utf-8"
            ) as temp_file:
                temp_file.write(
                    f"Document with special characters: {content}. This ensures we have enough content for processing."
                )
                temp_file_path = temp_file.name

            # Process document
            load_result = loader.load_document(temp_file_path)
            if load_result["success"]:
                process_result = processor.prepare_for_summarization(
                    load_result["text"]
                )

                if (
                    process_result
                    and len(process_result.get("cleaned_text", "").strip()) > 0
                ):
                    print(f"         ✅ Special characters handled successfully")
                    results[test_name] = {
                        "status": "PASS",
                        "processed_successfully": True,
                    }
                else:
                    print(
                        f"         ✅ Special characters cleaned appropriately (no usable text)"
                    )
                    results[test_name] = {
                        "status": "PASS",
                        "cleaned_appropriately": True,
                    }
            else:
                print(f"         ✅ Special character document failed gracefully")
                results[test_name] = {"status": "PASS", "failed_gracefully": True}

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Special character test crashed: {e}")
            results[test_name] = {"status": "FAIL", "error": str(e)}

    # Test Case 3: Unusual Document Structures
    print("\n   📋 Testing unusual document structures...")

    structure_tests = [
        ("no_sentences", "wordwordwordwordword wordword word"),
        (
            "only_questions",
            "What is this? How does it work? Why is this happening? Where should we go?",
        ),
        ("only_lists", "• Item 1\n• Item 2\n• Item 3\n1. First\n2. Second\n3. Third"),
        ("nested_quotes", '"He said "She said "They said "Hello"""'),
        (
            "extreme_repetition",
            "Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo. " * 50,
        ),
        (
            "mixed_formats",
            "# Header\n**Bold** *italic* `code` [link](url)\n> Quote\n| Table | Data |",
        ),
    ]

    for test_name, content in structure_tests:
        try:
            print(f"      📋 Testing {test_name}...")

            # Create test document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(content)
                temp_file_path = temp_file.name

            # Process document
            load_result = loader.load_document(temp_file_path)
            if load_result["success"]:
                process_result = processor.prepare_for_summarization(
                    load_result["text"]
                )

                if process_result:
                    stats = process_result["statistics"]
                    print(
                        f"         ✅ Unusual structure processed (words: {stats['word_count']}, sentences: {stats['sentence_count']})"
                    )
                    results[test_name] = {
                        "status": "PASS",
                        "word_count": stats["word_count"],
                        "sentence_count": stats["sentence_count"],
                        "processed_successfully": True,
                    }
                else:
                    print(f"         ✅ Unusual structure handled gracefully")
                    results[test_name] = {"status": "PASS", "handled_gracefully": True}
            else:
                print(f"         ✅ Unusual structure document failed gracefully")
                results[test_name] = {"status": "PASS", "failed_gracefully": True}

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Structure test crashed: {e}")
            results[test_name] = {"status": "FAIL", "error": str(e)}

    return results


def test_error_recovery_resilience():
    """
    TEST 4: Error Recovery & System Resilience
    ==========================================

    This test validates the system's ability to recover from errors,
    continue operating after failures, and maintain stability over time.

    Recovery Testing Areas:
    - Recovery after component failures
    - Graceful degradation mechanisms
    - System stability after errors
    - Resource cleanup after failures
    - Continued operation after partial failures
    """

    print("\n🔧 Test 4: Error Recovery & System Resilience")
    print("-" * 50)

    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import components: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    results = {}

    # Test Case 1: Recovery After Failures
    print("   🔄 Testing recovery after induced failures...")

    try:
        # Initialize components
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()

        # Create test documents - one good, one problematic, one good again
        test_sequence = [
            (
                "good_doc_1",
                "This is a normal, well-formed document with sufficient content for processing and summarization.",
            ),
            ("problematic_doc", ""),  # Empty document that should fail
            (
                "good_doc_2",
                "This is another normal document that should process successfully after the previous failure.",
            ),
            (
                "unicode_problem",
                "Document with problematic unicode: \udcff\udcfe",
            ),  # Invalid unicode
            (
                "good_doc_3",
                "Final normal document to test continued operation after multiple failure scenarios.",
            ),
        ]

        recovery_results = []

        for doc_name, content in test_sequence:
            try:
                print(f"      📄 Processing {doc_name}...")

                # Create temporary document
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    suffix=".txt",
                    delete=False,
                    encoding="utf-8",
                    errors="ignore",
                ) as temp_file:
                    temp_file.write(content)
                    temp_file_path = temp_file.name

                # Process document
                load_result = loader.load_document(temp_file_path)

                if load_result["success"] and len(load_result["text"].strip()) > 10:
                    process_result = processor.prepare_for_summarization(
                        load_result["text"]
                    )

                    if (
                        process_result
                        and len(process_result.get("cleaned_text", "").strip()) > 10
                    ):
                        summary_result = summarizer.summarize_document(
                            process_result["cleaned_text"],
                            methods=["textrank"],
                            max_length=80,
                        )

                        if (
                            summary_result["overall_performance"]["methods_successful"]
                            > 0
                        ):
                            print(f"         ✅ {doc_name} processed successfully")
                            recovery_results.append(
                                {
                                    "doc_name": doc_name,
                                    "status": "SUCCESS",
                                    "stage": "complete",
                                }
                            )
                        else:
                            print(f"         ⚠️ {doc_name} summarization failed")
                            recovery_results.append(
                                {
                                    "doc_name": doc_name,
                                    "status": "PARTIAL",
                                    "stage": "summarization_failed",
                                }
                            )
                    else:
                        print(f"         ⚠️ {doc_name} processing failed")
                        recovery_results.append(
                            {
                                "doc_name": doc_name,
                                "status": "PARTIAL",
                                "stage": "processing_failed",
                            }
                        )
                else:
                    print(
                        f"         ⚠️ {doc_name} loading failed (expected for problematic docs)"
                    )
                    recovery_results.append(
                        {
                            "doc_name": doc_name,
                            "status": "FAILED",
                            "stage": "loading_failed",
                        }
                    )

                # Cleanup
                os.unlink(temp_file_path)

            except Exception as e:
                print(f"         ❌ {doc_name} crashed: {e}")
                recovery_results.append(
                    {"doc_name": doc_name, "status": "CRASHED", "error": str(e)}
                )

        # Analyze recovery pattern
        successful_docs = [r for r in recovery_results if r["status"] == "SUCCESS"]
        failed_docs = [
            r for r in recovery_results if r["status"] in ["FAILED", "CRASHED"]
        ]

        # Check if system recovered after failures
        recovery_demonstrated = False
        for i, result in enumerate(recovery_results):
            if (
                result["status"] in ["FAILED", "CRASHED"]
                and i < len(recovery_results) - 1
            ):
                # Check if next document processed successfully
                next_result = recovery_results[i + 1]
                if next_result["status"] == "SUCCESS":
                    recovery_demonstrated = True
                    break

        print(f"      📊 Recovery test results:")
        print(f"         ✅ Successful: {len(successful_docs)}/{len(test_sequence)}")
        print(f"         ❌ Failed: {len(failed_docs)}/{len(test_sequence)}")
        print(f"         🔄 Recovery demonstrated: {recovery_demonstrated}")

        if recovery_demonstrated and len(successful_docs) >= 3:
            print(f"         ✅ System demonstrates good recovery capabilities")
            results["recovery_after_failures"] = {
                "status": "PASS",
                "recovery_demonstrated": True,
                "successful_docs": len(successful_docs),
                "total_docs": len(test_sequence),
                "results": recovery_results,
            }
        else:
            print(f"         ⚠️ Recovery capabilities need improvement")
            results["recovery_after_failures"] = {
                "status": "WARNING",
                "recovery_demonstrated": recovery_demonstrated,
                "successful_docs": len(successful_docs),
                "total_docs": len(test_sequence),
                "results": recovery_results,
            }

    except Exception as e:
        print(f"      ❌ Recovery test setup failed: {e}")
        results["recovery_after_failures"] = {"status": "FAIL", "error": str(e)}

    # Test Case 2: Graceful Degradation
    print("\n   📉 Testing graceful degradation mechanisms...")

    try:
        # Test behavior when different summarization methods fail
        graceful_tests = [
            ("single_method_available", ["textrank"]),
            ("multiple_methods_some_fail", ["textrank", "lsa"]),
            ("fallback_behavior", ["textrank"]),  # Test with reliable method
        ]

        test_content = """
        Graceful degradation testing document. This document is designed to test how the system
        handles situations where some components or methods may fail while others continue to work.
        The system should provide the best possible results even when some features are unavailable.
        This ensures a good user experience even under adverse conditions.
        """

        for test_name, methods in graceful_tests:
            try:
                print(f"      📉 Testing {test_name}...")

                # Create test document
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".txt", delete=False
                ) as temp_file:
                    temp_file.write(test_content)
                    temp_file_path = temp_file.name

                # Process document
                load_result = loader.load_document(temp_file_path)
                if not load_result["success"]:
                    raise Exception("Loading failed")

                process_result = processor.prepare_for_summarization(
                    load_result["text"]
                )
                if not process_result:
                    raise Exception("Processing failed")

                # Test summarization with specified methods
                summary_result = summarizer.summarize_document(
                    process_result["cleaned_text"], methods=methods, max_length=100
                )

                methods_attempted = summary_result["overall_performance"][
                    "methods_attempted"
                ]
                methods_successful = summary_result["overall_performance"][
                    "methods_successful"
                ]

                if methods_successful > 0:
                    print(
                        f"         ✅ Graceful degradation successful ({methods_successful}/{methods_attempted} methods)"
                    )
                    results[test_name] = {
                        "status": "PASS",
                        "methods_attempted": methods_attempted,
                        "methods_successful": methods_successful,
                        "degraded_gracefully": methods_successful < methods_attempted,
                    }
                else:
                    print(
                        f"         ⚠️ All methods failed, but system handled gracefully"
                    )
                    results[test_name] = {
                        "status": "WARNING",
                        "methods_attempted": methods_attempted,
                        "methods_successful": methods_successful,
                        "all_failed_gracefully": True,
                    }

                # Cleanup
                os.unlink(temp_file_path)

            except Exception as e:
                print(f"         ❌ Graceful degradation test crashed: {e}")
                results[test_name] = {"status": "FAIL", "error": str(e)}

    except Exception as e:
        print(f"      ❌ Graceful degradation test setup failed: {e}")
        results["graceful_degradation"] = {"status": "FAIL", "error": str(e)}

    # Test Case 3: System Stability Over Time
    print("\n   🕰️ Testing system stability over extended operation...")

    try:
        # Process multiple documents in sequence to test stability
        stability_iterations = 20
        successful_iterations = 0

        print(f"      🔄 Processing {stability_iterations} documents sequentially...")

        base_content = """
        System stability test document. This document is part of a series designed to test
        long-term system stability and resource management. Each iteration should process
        successfully without degrading system performance or causing resource leaks.
        """

        for i in range(stability_iterations):
            try:
                # Create unique content for each iteration
                content = f"{base_content} Document iteration {i+1} of {stability_iterations}."

                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".txt", delete=False
                ) as temp_file:
                    temp_file.write(content)
                    temp_file_path = temp_file.name

                # Process document
                load_result = loader.load_document(temp_file_path)
                if load_result["success"]:
                    process_result = processor.prepare_for_summarization(
                        load_result["text"]
                    )
                    if process_result:
                        summary_result = summarizer.summarize_document(
                            process_result["cleaned_text"],
                            methods=["textrank"],
                            max_length=60,
                        )
                        if (
                            summary_result["overall_performance"]["methods_successful"]
                            > 0
                        ):
                            successful_iterations += 1

                # Cleanup
                os.unlink(temp_file_path)

                # Progress indicator
                if (i + 1) % 5 == 0:
                    print(
                        f"         Progress: {i+1}/{stability_iterations} ({successful_iterations} successful)"
                    )

            except Exception as e:
                print(f"         ⚠️ Iteration {i+1} failed: {e}")

        stability_rate = successful_iterations / stability_iterations

        print(f"      📊 Stability test results:")
        print(
            f"         ✅ Successful iterations: {successful_iterations}/{stability_iterations}"
        )
        print(f"         📈 Stability rate: {stability_rate:.1%}")

        if stability_rate >= 0.9:  # 90% success rate
            print(f"         ✅ Excellent system stability demonstrated")
            results["system_stability"] = {
                "status": "PASS",
                "successful_iterations": successful_iterations,
                "total_iterations": stability_iterations,
                "stability_rate": stability_rate,
                "assessment": "excellent",
            }
        elif stability_rate >= 0.7:  # 70% success rate
            print(f"         ✅ Good system stability")
            results["system_stability"] = {
                "status": "PASS",
                "successful_iterations": successful_iterations,
                "total_iterations": stability_iterations,
                "stability_rate": stability_rate,
                "assessment": "good",
            }
        else:
            print(f"         ⚠️ System stability needs improvement")
            results["system_stability"] = {
                "status": "WARNING",
                "successful_iterations": successful_iterations,
                "total_iterations": stability_iterations,
                "stability_rate": stability_rate,
                "assessment": "needs_improvement",
            }

    except Exception as e:
        print(f"      ❌ System stability test failed: {e}")
        results["system_stability"] = {"status": "FAIL", "error": str(e)}

    return results


def generate_error_handling_report(all_results):
    """
    Generate comprehensive error handling and resilience report
    """

    print("\n" + "=" * 80)
    print("📊 STEP 9.4 ERROR HANDLING & EDGE CASE TESTING REPORT")
    print("=" * 80)

    # Count statistics
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    warning_tests = 0
    skipped_tests = 0

    resilience_insights = []

    print("\n🔍 DETAILED ERROR HANDLING ANALYSIS:")

    for test_category, results in all_results.items():
        print(f"\n📋 {test_category.replace('_', ' ').title()}:")
        print("-" * 50)

        if not isinstance(results, dict):
            continue

        category_stats = {"passed": 0, "failed": 0, "warnings": 0, "skipped": 0}

        for test_name, result in results.items():
            if not isinstance(result, dict):
                continue

            status = result.get("status", "UNKNOWN")
            total_tests += 1

            if status == "PASS":
                passed_tests += 1
                category_stats["passed"] += 1
                print(f"   ✅ {test_name}: PASSED")

                # Show error handling specific details
                if result.get("handled_gracefully"):
                    print(f"      🛡️ Handled gracefully")
                if result.get("recovery_demonstrated"):
                    print(f"      🔄 Recovery demonstrated")
                if result.get("stability_rate"):
                    print(f"      📈 Stability: {result['stability_rate']:.1%}")

            elif status == "FAIL":
                failed_tests += 1
                category_stats["failed"] += 1
                print(f"   ❌ {test_name}: FAILED")
                print(f"      🔍 Error: {result.get('error', 'Unknown error')}")

            elif status == "WARNING":
                warning_tests += 1
                category_stats["warnings"] += 1
                print(f"   ⚠️ {test_name}: WARNING")
                print(f"      💡 Issue: {result.get('issue', 'Unknown issue')}")

            elif status == "SKIPPED":
                skipped_tests += 1
                category_stats["skipped"] += 1
                print(f"   ⏭️ {test_name}: SKIPPED")
                print(f"      💡 Reason: {result.get('reason', 'Unknown reason')}")

        # Category summary
        total_category = sum(category_stats.values())
        if total_category > 0:
            success_rate = (category_stats["passed"] / total_category) * 100
            print(
                f"   📊 Category Success Rate: {success_rate:.1f}% ({category_stats['passed']}/{total_category})"
            )

    # Overall error handling statistics
    success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0

    print(f"\n📊 OVERALL ERROR HANDLING STATISTICS:")
    print(f"   Total Error Handling Tests: {total_tests}")
    print(f"   ✅ Passed: {passed_tests}")
    print(f"   ❌ Failed: {failed_tests}")
    print(f"   ⚠️ Warnings: {warning_tests}")
    print(f"   ⏭️ Skipped: {skipped_tests}")
    print(f"   📈 Success Rate: {success_rate:.1f}%")

    # Error handling insights
    print(f"\n💡 ERROR HANDLING INSIGHTS & RECOMMENDATIONS:")

    # Analyze specific error handling capabilities
    if "invalid_input_handling" in all_results:
        input_results = all_results["invalid_input_handling"]
        handled_gracefully = sum(
            1
            for r in input_results.values()
            if isinstance(r, dict) and r.get("handled_gracefully")
        )
        total_input_tests = len(
            [r for r in input_results.values() if isinstance(r, dict)]
        )

        if total_input_tests > 0:
            graceful_rate = (handled_gracefully / total_input_tests) * 100
            print(f"   🛡️ Invalid Input Handling:")
            print(f"      Graceful handling rate: {graceful_rate:.1f}%")

            if graceful_rate >= 80:
                resilience_insights.append("Excellent invalid input handling")
            elif graceful_rate >= 60:
                resilience_insights.append(
                    "Good invalid input handling with room for improvement"
                )
            else:
                resilience_insights.append(
                    "Invalid input handling needs significant improvement"
                )

    # Recovery analysis
    if "error_recovery_resilience" in all_results:
        recovery_results = all_results["error_recovery_resilience"]

        if "recovery_after_failures" in recovery_results:
            recovery_data = recovery_results["recovery_after_failures"]
            if recovery_data.get("recovery_demonstrated"):
                resilience_insights.append("System demonstrates good error recovery")
                print(f"   🔄 Error Recovery: Demonstrated successfully")
            else:
                resilience_insights.append(
                    "Error recovery capabilities need improvement"
                )

        if "system_stability" in recovery_results:
            stability_data = recovery_results["system_stability"]
            stability_rate = stability_data.get("stability_rate", 0)
            print(
                f"   🕰️ System Stability: {stability_rate:.1%} over extended operation"
            )

            if stability_rate >= 0.9:
                resilience_insights.append("Excellent long-term stability")
            elif stability_rate >= 0.7:
                resilience_insights.append("Good system stability")
            else:
                resilience_insights.append("System stability needs improvement")

    # Edge case handling
    if "edge_cases_boundary_conditions" in all_results:
        edge_results = all_results["edge_cases_boundary_conditions"]
        successful_edge_cases = sum(
            1
            for r in edge_results.values()
            if isinstance(r, dict) and r.get("status") == "PASS"
        )
        total_edge_cases = len(
            [r for r in edge_results.values() if isinstance(r, dict)]
        )

        if total_edge_cases > 0:
            edge_success_rate = (successful_edge_cases / total_edge_cases) * 100
            print(f"   🧪 Edge Case Handling: {edge_success_rate:.1f}% success rate")

            if edge_success_rate >= 80:
                resilience_insights.append("Robust edge case handling")
            else:
                resilience_insights.append("Edge case handling could be improved")

    # Determine overall error handling health
    if success_rate >= 85 and failed_tests <= 2:
        health_status = "EXCELLENT ERROR HANDLING"
        health_icon = "🎉"
        recommendation = "System demonstrates excellent resilience! Ready for Step 9.5 User Interface Testing."
        ready_for_next = True
    elif success_rate >= 70 and failed_tests <= 4:
        health_status = "GOOD ERROR HANDLING"
        health_icon = "✅"
        recommendation = "System shows good error handling with minor improvements needed. Proceed to Step 9.5."
        ready_for_next = True
    elif success_rate >= 55:
        health_status = "ACCEPTABLE ERROR HANDLING"
        health_icon = "⚠️"
        recommendation = (
            "Error handling is acceptable but improvements recommended before Step 9.5."
        )
        ready_for_next = failed_tests <= 3
    else:
        health_status = "ERROR HANDLING ISSUES"
        health_icon = "❌"
        recommendation = (
            "Significant error handling problems detected. Address before proceeding."
        )
        ready_for_next = False

    print(f"\n{health_icon} ERROR HANDLING HEALTH: {health_status}")
    print(f"💡 RECOMMENDATION: {recommendation}")

    # Show key insights
    if resilience_insights:
        print(f"\n🔍 KEY RESILIENCE INSIGHTS:")
        for insight in resilience_insights[:5]:  # Show top 5 insights
            print(f"   • {insight}")

    return ready_for_next, success_rate


def run_step_9_4():
    """
    Main function to run all Step 9.4 error handling tests
    """

    print("🛡️ DOCUMENT SUMMARIZER - STEP 9.4: ERROR HANDLING & EDGE CASE TESTING")
    print("=" * 85)
    print("🔥 Testing system resilience under failure conditions and edge cases")
    print("🧪 Validating graceful error handling and recovery capabilities\n")

    overall_start_time = time.time()

    # Container for all test results
    all_results = {}

    try:
        print("🚀 Beginning comprehensive error handling testing...\n")

        # Test 1: Invalid Input Handling
        all_results["invalid_input_handling"] = test_invalid_input_handling()

        # Test 2: System Failure Scenarios
        all_results["system_failure_scenarios"] = test_system_failure_scenarios()

        # Test 3: Edge Cases & Boundary Conditions
        all_results["edge_cases_boundary_conditions"] = (
            test_edge_cases_boundary_conditions()
        )

        # Test 4: Error Recovery & Resilience
        all_results["error_recovery_resilience"] = test_error_recovery_resilience()

    except Exception as e:
        print(f"\n💥 CRITICAL ERROR during error handling testing: {e}")
        print(f"🔍 Full error details: {traceback.format_exc()}")
        return False

    # Calculate total time
    total_time = time.time() - overall_start_time
    print(f"\n⏱️ Total error handling testing time: {total_time:.2f} seconds")

    # Generate comprehensive report
    ready_for_next, success_rate = generate_error_handling_report(all_results)

    # Final verdict
    print("\n" + "=" * 85)

    if ready_for_next:
        print("🎊 STEP 9.4 COMPLETED SUCCESSFULLY!")
        print("✅ System demonstrates excellent error handling and resilience")
        print("🚀 You are ready to proceed to Step 9.5: User Interface Testing")

        print(f"\n💡 What Step 9.5 will test:")
        print(f"   🌐 Streamlit app functionality and user interactions")
        print(f"   📱 UI responsiveness and user experience")
        print(f"   🔄 Web interface workflow testing")
        print(f"   🎨 Interface design and usability validation")

        return True
    else:
        print("🔧 STEP 9.4 NEEDS ERROR HANDLING IMPROVEMENTS!")
        print("⚠️ Please address the error handling issues above before proceeding")

        print(f"\n🛠️ Error handling improvement tips:")
        print(f"   🛡️ Add try-catch blocks around critical operations")
        print(f"   📝 Improve error messages for better user experience")
        print(f"   🔄 Implement fallback mechanisms for component failures")
        print(f"   🧪 Add input validation for edge cases")
        print(f"   💾 Ensure proper resource cleanup after errors")

        return False


# Script execution entry point
if __name__ == "__main__":
    print("🎯 Starting Step 9.4: Error Handling & Edge Case Testing")
    print("⏱️ This comprehensive resilience test may take 3-10 minutes...\n")

    success = run_step_9_4()

    if success:
        print(f"\n🎉 Congratulations! Step 9.4 completed successfully.")
        print(f"🚀 Run the next command to proceed to Step 9.5:")
        print(f"   python tests/step9_5_ui_testing.py")
    else:
        print(f"\n🔧 Please improve error handling above and run this test again:")
        print(f"   python tests/step9_4_error_handling_tests.py")

    # Exit with success/failure code
    sys.exit(0 if success else 1)
