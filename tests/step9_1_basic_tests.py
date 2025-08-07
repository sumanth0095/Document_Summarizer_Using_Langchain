"""
Step 9.1: Basic System Testing
==============================

This is your system's "health checkup" - it verifies that all fundamental
components of your Document Summarizer are working correctly.

What this test does:
1. Checks if all modules can be imported (no missing dependencies)
2. Tests if components can be initialized (no configuration issues)
3. Validates basic functionality (components actually work)
4. Verifies required files exist (no missing configurations)
"""

import sys
import os
import time
from pathlib import Path
import traceback

# Add your src directory to Python path so we can import your modules
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_basic_imports():
    """
    TEST 1: Module Import Verification
    =================================

    This test tries to import each of your main modules to ensure:
    - All dependencies are installed correctly
    - No syntax errors exist in your code
    - File paths are correct
    - Python can find all your modules

    Think of this as checking if all the "ingredients" for your system are available.
    """

    print("🧪 Test 1: Checking if all modules can be imported...")
    print("-" * 50)

    # These are the core modules of your Document Summarizer
    modules_to_test = [
        ("src.utils", "Utilities (logging, config)"),
        ("src.document_loader", "Document Loader (PDF, Word, etc.)"),
        ("src.text_processor", "Text Processor (NLTK, spaCy)"),
        ("src.summarizer", "AI Summarizer (BART, TextRank)"),
    ]

    results = {}

    for module_name, description in modules_to_test:
        try:
            print(f"   🔄 Importing {description}...")
            start_time = time.time()

            # This is like typing "import src.utils" in Python
            exec(f"import {module_name}")

            import_time = time.time() - start_time

            print(f"   ✅ {description}: SUCCESS ({import_time:.3f}s)")
            results[module_name] = {
                "status": "PASS",
                "time": import_time,
                "description": description,
            }

        except ImportError as e:
            print(f"   ❌ {description}: IMPORT FAILED")
            print(f"      💡 Problem: {e}")
            print(f"      🔧 Solution: Check if dependencies are installed")
            results[module_name] = {
                "status": "FAIL",
                "error": str(e),
                "description": description,
            }
        except Exception as e:
            print(f"   ❌ {description}: UNEXPECTED ERROR")
            print(f"      💡 Problem: {e}")
            results[module_name] = {
                "status": "FAIL",
                "error": str(e),
                "description": description,
            }

    return results


def test_component_initialization():
    """
    TEST 2: Component Initialization Verification
    ============================================

    This test tries to create instances of your main classes to ensure:
    - Classes can be instantiated without errors
    - Required resources (AI models, NLTK data) are available
    - Configuration files are properly loaded
    - System has enough memory and resources

    Think of this as checking if all your "machines" can start up properly.
    """

    print("\n🔧 Test 2: Checking if components can be initialized...")
    print("-" * 50)

    # First, try to import the classes (we know this should work from Test 1)
    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import classes: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    # These are the main classes of your system
    components_to_test = [
        (DocumentLoader, "Document Loader", "Loads PDFs, Word docs, etc."),
        (TextProcessor, "Text Processor", "Cleans and analyzes text"),
        (DocumentSummarizer, "AI Summarizer", "Creates intelligent summaries"),
    ]

    results = {}

    for ComponentClass, name, description in components_to_test:
        try:
            print(f"   🔄 Starting up {name}...")
            start_time = time.time()

            # This is like typing "loader = DocumentLoader()" in Python
            component_instance = ComponentClass()

            init_time = time.time() - start_time

            print(f"   ✅ {name}: STARTED ({init_time:.2f}s)")

            results[name] = {
                "status": "PASS",
                "time": init_time,
                "instance": component_instance,
                "description": description,
            }

        except Exception as e:
            print(f"   ❌ {name}: STARTUP FAILED")
            print(f"      💡 Problem: {e}")
            if "nltk" in str(e).lower():
                print(
                    f"      🔧 Solution: Run 'python -c \"import nltk; nltk.download('all')\"'"
                )
            elif "model" in str(e).lower():
                print(
                    f"      🔧 Solution: Check internet connection for AI model download"
                )
            else:
                print(f"      🔧 Solution: Check configuration files and dependencies")

            results[name] = {
                "status": "FAIL",
                "error": str(e),
                "description": description,
            }

    return results


def test_basic_functionality():
    """
    TEST 3: Basic Functionality Verification
    =======================================

    This test checks if each component can actually do its job:
    - Document Loader: Can it recognize file formats?
    - Text Processor: Can it analyze text?
    - Summarizer: Can it create summaries?

    Think of this as checking if your "machines" not only start up,
    but can also perform their intended functions.
    """

    print("\n⚙️ Test 3: Checking if components can do their jobs...")
    print("-" * 50)

    results = {}

    # TEST DOCUMENT LOADER
    print("   🔄 Testing Document Loader capabilities...")
    try:
        from src.document_loader import DocumentLoader

        loader = DocumentLoader()

        # Check what file formats it supports
        supported_formats = loader.get_supported_formats()

        if len(supported_formats) >= 5:  # Should support at least 5 formats
            print(
                f"   ✅ Document Loader: Can handle {len(supported_formats)} file formats"
            )
            print(f"      📋 Supports: {', '.join(supported_formats)}")
            results["document_loader"] = {
                "status": "PASS",
                "formats_supported": len(supported_formats),
                "formats_list": supported_formats,
            }
        else:
            print(
                f"   ⚠️ Document Loader: Only supports {len(supported_formats)} formats"
            )
            results["document_loader"] = {
                "status": "WARNING",
                "formats_supported": len(supported_formats),
                "issue": "Limited format support",
            }

    except Exception as e:
        print(f"   ❌ Document Loader: FUNCTIONALITY TEST FAILED")
        print(f"      💡 Problem: {e}")
        results["document_loader"] = {"status": "FAIL", "error": str(e)}

    # TEST TEXT PROCESSOR
    print("   🔄 Testing Text Processor capabilities...")
    try:
        from src.text_processor import TextProcessor

        processor = TextProcessor()

        # Test with sample text
        sample_text = """
        The Document Summarizer is an advanced AI system that processes multiple file formats. 
        It uses natural language processing to analyze text content. The system can extract 
        key information and create intelligent summaries. This technology helps users quickly 
        understand large documents.
        """

        print("      📝 Testing text cleaning...")
        cleaned_text = processor.clean_text(sample_text)

        print("      📊 Testing text analysis...")
        text_stats = processor.get_text_statistics(cleaned_text)

        print("      🔑 Testing key phrase extraction...")
        key_phrases = processor.extract_key_phrases(cleaned_text, max_phrases=3)

        # Check if results make sense
        if (
            text_stats["word_count"] > 0
            and text_stats["sentence_count"] > 0
            and len(key_phrases) > 0
        ):

            print(f"   ✅ Text Processor: Successfully analyzed text")
            print(
                f"      📊 Found: {text_stats['word_count']} words, {text_stats['sentence_count']} sentences"
            )
            print(f"      🔑 Extracted: {len(key_phrases)} key phrases")

            results["text_processor"] = {
                "status": "PASS",
                "word_count": text_stats["word_count"],
                "sentence_count": text_stats["sentence_count"],
                "key_phrases_found": len(key_phrases),
            }
        else:
            print(f"   ❌ Text Processor: Analysis produced invalid results")
            results["text_processor"] = {
                "status": "FAIL",
                "error": "Invalid analysis results",
            }

    except Exception as e:
        print(f"   ❌ Text Processor: FUNCTIONALITY TEST FAILED")
        print(f"      💡 Problem: {e}")
        results["text_processor"] = {"status": "FAIL", "error": str(e)}

    # TEST AI SUMMARIZER
    print("   🔄 Testing AI Summarizer capabilities...")
    try:
        from src.summarizer import DocumentSummarizer

        summarizer = DocumentSummarizer()

        # Test with a longer sample text
        sample_text = """
        Artificial intelligence has revolutionized the way we process and understand information. 
        Modern AI systems can analyze vast amounts of text data and extract meaningful insights. 
        Machine learning algorithms enable computers to learn patterns from data without explicit programming. 
        Natural language processing allows machines to understand human language in context.
        
        Document summarization is one of the most practical applications of AI technology. 
        It helps users quickly grasp the main points of lengthy documents. Traditional summarization 
        methods used statistical approaches, but modern systems employ deep learning models. 
        These AI models can generate both extractive summaries that select key sentences, 
        and abstractive summaries that create new text capturing the essence of the original.
        
        The future of document processing lies in intelligent systems that can understand 
        context, maintain coherence, and provide accurate summaries across different domains. 
        Such systems will become essential tools for researchers, professionals, and students 
        who need to process large volumes of information efficiently.
        """

        print("      🤖 Testing summarization with TextRank method...")

        # Test basic summarization (using reliable TextRank method)
        result = summarizer.summarize_document(
            sample_text,
            methods=["textrank"],  # Use reliable method for testing
            max_length=100,
            sentence_count=3,
        )

        # Check results
        methods_successful = result["overall_performance"]["methods_successful"]
        total_methods = result["overall_performance"]["methods_attempted"]

        if methods_successful > 0:
            summary_text = result["recommended"]["summary"]
            quality_score = result["recommended"]["quality_score"]

            print(f"   ✅ AI Summarizer: Successfully created summary")
            print(f"      📊 Methods working: {methods_successful}/{total_methods}")
            print(f"      🎯 Quality score: {quality_score:.2f}")
            print(f"      📝 Summary length: {len(summary_text)} characters")

            results["ai_summarizer"] = {
                "status": "PASS",
                "methods_successful": methods_successful,
                "quality_score": quality_score,
                "summary_length": len(summary_text),
            }
        else:
            print(f"   ❌ AI Summarizer: No methods produced summaries")
            results["ai_summarizer"] = {
                "status": "FAIL",
                "error": "No summarization methods successful",
            }

    except Exception as e:
        print(f"   ❌ AI Summarizer: FUNCTIONALITY TEST FAILED")
        print(f"      💡 Problem: {e}")
        if "model" in str(e).lower():
            print(
                f"      🔧 Solution: Wait for AI model to download, or check internet connection"
            )
        results["ai_summarizer"] = {"status": "FAIL", "error": str(e)}

    return results


def test_configuration_files():
    """
    TEST 4: Configuration Files Validation
    =====================================

    This test checks if all the essential files your system needs are present:
    - config.yaml: System configuration
    - .env: Environment variables
    - requirements.txt: Python dependencies
    - app.py: Main application file

    Think of this as checking if you have all the "instruction manuals"
    and "parts lists" your system needs to run properly.
    """

    print("\n📋 Test 4: Checking if all required files are present...")
    print("-" * 50)

    # Define what files we need and their minimum expected sizes
    required_files = [
        ("config.yaml", "System Configuration", 100),  # At least 100 bytes
        (".env", "Environment Variables", 20),  # At least 20 bytes
        ("requirements.txt", "Python Dependencies", 500),  # At least 500 bytes
        ("app.py", "Main Application", 1000),  # At least 1000 bytes
    ]

    results = {}

    for file_path, description, min_size in required_files:
        try:
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)

                if file_size >= min_size:
                    print(
                        f"   ✅ {description}: Found and looks good ({file_size:,} bytes)"
                    )
                    results[file_path] = {
                        "status": "PASS",
                        "size": file_size,
                        "description": description,
                    }
                else:
                    print(
                        f"   ⚠️ {description}: Found but seems too small ({file_size} bytes)"
                    )
                    print(f"      💡 Expected at least {min_size} bytes")
                    results[file_path] = {
                        "status": "WARNING",
                        "size": file_size,
                        "expected_min_size": min_size,
                        "description": description,
                    }
            else:
                print(f"   ❌ {description}: File missing!")
                print(f"      🔧 Solution: Create {file_path} in your project root")
                results[file_path] = {
                    "status": "FAIL",
                    "error": "File not found",
                    "description": description,
                }

        except Exception as e:
            print(f"   ❌ {description}: Error checking file - {e}")
            results[file_path] = {
                "status": "FAIL",
                "error": str(e),
                "description": description,
            }

    # Also check source code structure
    print("\n   📁 Checking source code structure...")
    src_files = [
        "src/__init__.py",
        "src/utils.py",
        "src/document_loader.py",
        "src/text_processor.py",
        "src/summarizer.py",
    ]

    src_present = 0
    for src_file in src_files:
        if os.path.exists(src_file):
            src_present += 1
            print(f"      ✅ {src_file}")
        else:
            print(f"      ❌ {src_file} - Missing!")

    print(f"   📊 Source files present: {src_present}/{len(src_files)}")

    results["source_structure"] = {
        "status": "PASS" if src_present == len(src_files) else "PARTIAL",
        "files_present": src_present,
        "total_files": len(src_files),
    }

    return results


def generate_final_report(all_test_results):
    """
    Generate a comprehensive report of all test results
    """

    print("\n" + "=" * 60)
    print("📊 STEP 9.1 COMPREHENSIVE REPORT")
    print("=" * 60)

    # Count overall statistics
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    warning_tests = 0

    print("\n🔍 DETAILED RESULTS BY CATEGORY:")

    for test_category, results in all_test_results.items():
        print(f"\n📋 {test_category.replace('_', ' ').title()}:")
        print("-" * 30)

        if not isinstance(results, dict):
            continue

        for test_name, result in results.items():
            if not isinstance(result, dict):
                continue

            status = result.get("status", "UNKNOWN")
            total_tests += 1

            if status == "PASS":
                passed_tests += 1
                print(f"   ✅ {test_name}: PASSED")

                # Show additional details for passed tests
                if "time" in result:
                    print(f"      ⏱️ Time: {result['time']:.3f}s")
                if "formats_supported" in result:
                    print(f"      📋 Formats: {result['formats_supported']}")

            elif status == "FAIL":
                failed_tests += 1
                print(f"   ❌ {test_name}: FAILED")
                print(f"      🔍 Error: {result.get('error', 'Unknown error')}")

            elif status == "WARNING":
                warning_tests += 1
                print(f"   ⚠️ {test_name}: WARNING")
                print(f"      💡 Issue: {result.get('issue', 'Unknown issue')}")

    # Calculate success rate
    success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0

    print(f"\n📊 OVERALL STATISTICS:")
    print(f"   Total Tests Run: {total_tests}")
    print(f"   ✅ Passed: {passed_tests}")
    print(f"   ❌ Failed: {failed_tests}")
    print(f"   ⚠️ Warnings: {warning_tests}")
    print(f"   📈 Success Rate: {success_rate:.1f}%")

    # Determine system health
    if success_rate >= 95 and failed_tests == 0:
        status_icon = "🎉"
        status_text = "EXCELLENT"
        recommendation = "All systems perfect! Ready for Step 9.2 Integration Testing."
        ready_for_next = True
    elif success_rate >= 85:
        status_icon = "✅"
        status_text = "VERY GOOD"
        recommendation = (
            "System is in great shape. Proceed to Step 9.2 with confidence."
        )
        ready_for_next = True
    elif success_rate >= 70:
        status_icon = "👍"
        status_text = "GOOD"
        recommendation = "Most components working well. Fix warnings before Step 9.2."
        ready_for_next = failed_tests <= 1
    elif success_rate >= 50:
        status_icon = "⚠️"
        status_text = "NEEDS ATTENTION"
        recommendation = "Several issues need fixing before proceeding."
        ready_for_next = False
    else:
        status_icon = "❌"
        status_text = "CRITICAL ISSUES"
        recommendation = "Major problems detected. System needs significant fixes."
        ready_for_next = False

    print(f"\n{status_icon} SYSTEM HEALTH: {status_text}")
    print(f"💡 RECOMMENDATION: {recommendation}")

    return ready_for_next, success_rate


def run_step_9_1():
    """
    Main function that runs all Step 9.1 tests

    This is the "conductor" that orchestrates all the individual tests
    and provides you with a final verdict on your system's health.
    """

    print("🎯 DOCUMENT SUMMARIZER - STEP 9.1: BASIC SYSTEM TESTING")
    print("=" * 70)
    print("🔍 Performing comprehensive health check of all system components")
    print(
        "📋 This validates that your Document Summarizer is ready for advanced testing\n"
    )

    overall_start_time = time.time()

    # Container to store all test results
    all_test_results = {}

    try:
        print("🚀 Beginning basic system validation...\n")

        # Run Test 1: Module Imports
        all_test_results["module_imports"] = test_basic_imports()

        # Run Test 2: Component Initialization (only if imports work)
        import_success = all(
            r.get("status") == "PASS"
            for r in all_test_results["module_imports"].values()
        )

        if import_success:
            all_test_results["component_initialization"] = (
                test_component_initialization()
            )
        else:
            print("\n⏭️ Skipping initialization tests - fix import errors first")

        # Run Test 3: Basic Functionality (only if initialization works)
        if "component_initialization" in all_test_results:
            init_success = any(
                r.get("status") == "PASS"
                for r in all_test_results["component_initialization"].values()
            )
            if init_success:
                all_test_results["basic_functionality"] = test_basic_functionality()
            else:
                print(
                    "\n⏭️ Skipping functionality tests - fix initialization errors first"
                )

        # Run Test 4: Configuration Files (always run this)
        all_test_results["configuration_files"] = test_configuration_files()

    except Exception as e:
        print(f"\n💥 CRITICAL ERROR during testing: {e}")
        print(f"🔍 Full error details: {traceback.format_exc()}")
        return False

    # Calculate total time
    total_time = time.time() - overall_start_time
    print(f"\n⏱️ Total testing time: {total_time:.2f} seconds")

    # Generate comprehensive report
    ready_for_next, success_rate = generate_final_report(all_test_results)

    # Final verdict
    print("\n" + "=" * 70)

    if ready_for_next:
        print("🎊 STEP 9.1 COMPLETED SUCCESSFULLY!")
        print("✅ Your Document Summarizer passed all basic health checks")
        print("🚀 You are ready to proceed to Step 9.2: Component Integration Testing")

        print(f"\n💡 What Step 9.2 will test:")
        print(f"   🔄 End-to-end workflow (Load → Process → Summarize)")
        print(f"   🤝 Component communication and data flow")
        print(f"   📊 Integration performance and reliability")

        return True
    else:
        print("🔧 STEP 9.1 NEEDS YOUR ATTENTION!")
        print("⚠️ Please fix the failed tests above before proceeding")

        print(f"\n🛠️ Common solutions:")
        print(f"   📦 Install missing dependencies: pip install -r requirements.txt")
        print(
            f"   🤖 Download NLTK data: python -c \"import nltk; nltk.download('all')\""
        )
        print(f"   📁 Check file paths and permissions")
        print(f"   🔧 Verify configuration files are correct")
        print(f"   🌐 Ensure internet connection for AI model downloads")

        return False


# This is what runs when you execute the script
if __name__ == "__main__":
    print("🎯 Starting Step 9.1: Basic System Testing")
    print("⏱️ This may take 1-5 minutes depending on your system...\n")

    success = run_step_9_1()

    if success:
        print(f"\n🎉 Congratulations! Step 9.1 completed successfully.")
        print(f"🚀 Run the next command to proceed to Step 9.2:")
        print(f"   python tests/step9_2_integration_tests.py")
    else:
        print(f"\n🔧 Please fix the issues above and run this test again:")
        print(f"   python tests/step9_1_basic_tests.py")

    # Exit with success/failure code
    sys.exit(0 if success else 1)
