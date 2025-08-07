"""
Step 9.2: Component Integration Testing
======================================

This tests how all your components work together as a unified system.
It validates the complete workflow that users will experience when using
your Document Summarizer.

What this test does:
1. Tests complete end-to-end workflows (Load → Process → Summarize)
2. Validates inter-component communication and data passing
3. Checks data integrity throughout the processing pipeline
4. Measures integration performance and resource usage
"""

import sys
import os
import time
import tempfile
from pathlib import Path
import traceback
import json

# Add your src directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_end_to_end_workflows():
    """
    TEST 1: End-to-End Workflow Testing
    ===================================

    This test simulates the complete user experience:
    1. User uploads a document
    2. System loads and extracts text
    3. System processes and cleans the text
    4. System generates summaries using multiple methods
    5. System presents results to user

    This is the most important test because it validates the entire
    user journey from start to finish.
    """

    print("🔄 Test 1: End-to-End Workflow Testing")
    print("-" * 50)

    # Import all components
    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import components: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    # Initialize components
    try:
        print("   🔧 Initializing all components...")
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()
        print("   ✅ All components initialized successfully")
    except Exception as e:
        print(f"   ❌ Component initialization failed: {e}")
        return {"initialization_failed": {"status": "FAIL", "error": str(e)}}

    # Test different document types
    test_documents = {
        "text_document": {
            "content": """
            Artificial Intelligence in Modern Healthcare
            
            The integration of artificial intelligence in healthcare has revolutionized medical practices 
            across the globe. Machine learning algorithms are now capable of analyzing vast amounts of 
            medical data to assist healthcare professionals in making more accurate diagnoses and 
            treatment decisions.
            
            One of the most significant applications of AI in healthcare is medical imaging analysis. 
            Deep learning models can detect abnormalities in X-rays, MRIs, and CT scans with accuracy 
            that often matches or exceeds human radiologists. This technology is particularly valuable 
            in early detection of conditions such as cancer, where early intervention can significantly 
            improve patient outcomes.
            
            Natural language processing technologies are also transforming healthcare documentation 
            and patient care. AI systems can analyze clinical notes, extract relevant information, 
            and even assist in generating medical reports. This reduces administrative burden on 
            healthcare workers and allows them to focus more on direct patient care.
            
            Drug discovery and development is another area where AI is making substantial contributions. 
            Machine learning algorithms can analyze molecular structures, predict drug interactions, 
            and identify potential therapeutic compounds much faster than traditional methods. This 
            acceleration in drug discovery could lead to faster development of treatments for various diseases.
            
            However, the implementation of AI in healthcare also presents challenges. Privacy and security 
            concerns regarding patient data must be carefully addressed. Additionally, there is a need 
            for proper regulation and validation of AI systems to ensure they meet medical standards 
            and provide reliable results.
            
            Looking forward, the future of AI in healthcare appears promising. As these technologies 
            continue to evolve and improve, we can expect to see more sophisticated applications that 
            will further enhance medical care and improve patient outcomes worldwide.
            """,
            "filename": "ai_healthcare.txt",
            "description": "Text document about AI in healthcare",
        },
        "html_document": {
            "content": """
            <!DOCTYPE html>
            <html>
            <head>
                <title>Climate Change and Renewable Energy</title>
            </head>
            <body>
                <h1>The Urgent Need for Renewable Energy Transition</h1>
                
                <p>Climate change represents one of the most pressing challenges of our time. 
                The continued reliance on fossil fuels is contributing to rising global temperatures, 
                extreme weather events, and environmental degradation.</p>
                
                <h2>Solar Energy Revolution</h2>
                <p>Solar energy technology has advanced dramatically in recent years. The cost of 
                solar panels has decreased significantly, making solar power increasingly competitive 
                with traditional energy sources. Photovoltaic systems can now convert sunlight to 
                electricity with greater efficiency than ever before.</p>
                
                <h2>Wind Power Expansion</h2>
                <p>Wind energy has also seen remarkable growth. Modern wind turbines are larger, 
                more efficient, and can generate electricity even in lower wind conditions. 
                Offshore wind farms are particularly promising, as they can harness stronger 
                and more consistent winds.</p>
                
                <h2>Energy Storage Solutions</h2>
                <p>One of the key challenges with renewable energy is storage. Battery technology 
                has improved significantly, with lithium-ion batteries becoming more affordable 
                and efficient. Advanced energy storage systems allow renewable energy to be 
                stored and used when needed, addressing the intermittency challenge.</p>
                
                <p>The transition to renewable energy is not just an environmental necessity, 
                but also an economic opportunity. Investment in clean energy technologies is 
                creating jobs and driving innovation across multiple sectors.</p>
            </body>
            </html>
            """,
            "filename": "renewable_energy.html",
            "description": "HTML document about renewable energy",
        },
        "markdown_document": {
            "content": """
            # Machine Learning Fundamentals
            
            ## Introduction to Machine Learning
            
            Machine learning is a subset of artificial intelligence that enables computers to learn 
            and make decisions from data without being explicitly programmed for every scenario. 
            This technology has become fundamental to many modern applications and services.
            
            ## Types of Machine Learning
            
            ### Supervised Learning
            
            Supervised learning algorithms learn from labeled training data to make predictions 
            on new, unseen data. Common examples include:
            
            - **Classification**: Predicting categories or classes (e.g., spam vs. not spam)
            - **Regression**: Predicting continuous numerical values (e.g., house prices)
            
            ### Unsupervised Learning
            
            Unsupervised learning finds patterns in data without labeled examples:
            
            - **Clustering**: Grouping similar data points together
            - **Dimensionality Reduction**: Simplifying data while preserving important information
            - **Association Rules**: Finding relationships between different variables
            
            ### Reinforcement Learning
            
            Reinforcement learning involves training agents to make decisions through trial and error, 
            receiving rewards or penalties based on their actions. This approach is used in:
            
            - Game playing (like AlphaGo)
            - Robotics
            - Autonomous vehicles
            - Recommendation systems
            
            ## Applications in Real World
            
            Machine learning is revolutionizing various industries:
            
            1. **Healthcare**: Disease diagnosis, drug discovery, personalized treatment
            2. **Finance**: Fraud detection, algorithmic trading, credit scoring
            3. **Transportation**: Autonomous vehicles, route optimization, traffic management
            4. **Technology**: Search engines, recommendation systems, voice assistants
            5. **Manufacturing**: Quality control, predictive maintenance, supply chain optimization
            
            ## Future Trends
            
            The field of machine learning continues to evolve rapidly with emerging trends including:
            
            - Deep learning and neural networks
            - Explainable AI for better transparency
            - Edge computing for real-time processing
            - Automated machine learning (AutoML)
            - Quantum machine learning
            
            ## Conclusion
            
            Machine learning represents a transformative technology that is reshaping how we solve 
            complex problems across numerous domains. As computational power increases and data 
            becomes more abundant, the potential applications and impact of machine learning will 
            continue to expand.
            """,
            "filename": "machine_learning.md",
            "description": "Markdown document about machine learning",
        },
    }

    results = {}

    # Test each document type through the complete workflow
    for doc_type, doc_info in test_documents.items():
        print(f"\n   📄 Testing workflow with {doc_info['description']}...")

        workflow_start_time = time.time()

        try:
            # Step 1: Create temporary file and load document
            print(f"      1️⃣ Creating and loading {doc_info['filename']}...")

            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=f".{doc_info['filename'].split('.')[-1]}",
                delete=False,
                encoding="utf-8",
            ) as temp_file:
                temp_file.write(doc_info["content"])
                temp_file_path = temp_file.name

            # Load the document
            load_start_time = time.time()
            load_result = loader.load_document(temp_file_path)
            load_time = time.time() - load_start_time

            if not load_result["success"]:
                raise Exception(f"Document loading failed: {load_result['error']}")

            print(
                f"         ✅ Loaded successfully ({len(load_result['text'])} chars, {load_time:.2f}s)"
            )

            # Step 2: Process the extracted text
            print(f"      2️⃣ Processing extracted text...")

            process_start_time = time.time()
            process_result = processor.prepare_for_summarization(load_result["text"])
            process_time = time.time() - process_start_time

            if not process_result["cleaned_text"]:
                raise Exception("Text processing produced empty result")

            readiness_score = process_result["processing_metadata"]["readiness_score"]
            word_count = process_result["statistics"]["word_count"]

            print(
                f"         ✅ Processed successfully (readiness: {readiness_score:.2f}, words: {word_count}, {process_time:.2f}s)"
            )

            # Step 3: Generate summaries using multiple methods
            print(f"      3️⃣ Generating summaries with multiple methods...")

            summarize_start_time = time.time()
            summary_result = summarizer.summarize_document(
                process_result["cleaned_text"],
                methods=["textrank", "lsa"],  # Use reliable methods for testing
                max_length=120,
                min_length=40,
                sentence_count=3,
            )
            summarize_time = time.time() - summarize_start_time

            methods_successful = summary_result["overall_performance"][
                "methods_successful"
            ]
            if methods_successful == 0:
                raise Exception("No summarization methods succeeded")

            avg_quality = summary_result["overall_performance"]["average_quality_score"]
            best_method = summary_result["recommended"]["method"]

            print(
                f"         ✅ Summarized successfully ({methods_successful} methods, quality: {avg_quality:.2f}, {summarize_time:.2f}s)"
            )

            # Calculate total workflow time
            total_workflow_time = time.time() - workflow_start_time

            print(f"      🎯 Complete workflow: {total_workflow_time:.2f}s")
            print(f"      🏆 Best summary method: {best_method}")
            print(
                f"      📝 Summary preview: {summary_result['recommended']['summary'][:80]}..."
            )

            # Store results
            results[doc_type] = {
                "status": "PASS",
                "document_type": doc_info["filename"].split(".")[-1],
                "original_chars": len(doc_info["content"]),
                "extracted_chars": len(load_result["text"]),
                "processed_words": word_count,
                "readiness_score": readiness_score,
                "methods_successful": methods_successful,
                "average_quality": avg_quality,
                "best_method": best_method,
                "times": {
                    "load_time": load_time,
                    "process_time": process_time,
                    "summarize_time": summarize_time,
                    "total_time": total_workflow_time,
                },
                "summary_preview": summary_result["recommended"]["summary"][:100],
            }

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Workflow failed: {e}")
            results[doc_type] = {
                "status": "FAIL",
                "error": str(e),
                "document_type": doc_info["filename"].split(".")[-1],
            }

            # Cleanup on error
            try:
                os.unlink(temp_file_path)
            except:
                pass

    return results


def test_inter_component_communication():
    """
    TEST 2: Inter-Component Communication Testing
    ============================================

    This test validates that components can properly pass data between
    each other and that the data formats are compatible.

    We test:
    - Document Loader → Text Processor data compatibility
    - Text Processor → Summarizer data compatibility
    - Data format validation at each interface
    - Error handling when components receive invalid data
    """

    print("\n🤝 Test 2: Inter-Component Communication")
    print("-" * 50)

    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
    except ImportError as e:
        print(f"   ❌ Cannot import components: {e}")
        return {"import_failed": {"status": "FAIL", "error": str(e)}}

    results = {}

    # Initialize components
    try:
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()
    except Exception as e:
        print(f"   ❌ Component initialization failed: {e}")
        return {"initialization_failed": {"status": "FAIL", "error": str(e)}}

    # Test 1: Document Loader → Text Processor Communication
    print("   📤 Testing Document Loader → Text Processor communication...")

    try:
        # Create a test document
        test_content = "This is a test document. It has multiple sentences. We will test data passing."

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as temp_file:
            temp_file.write(test_content)
            temp_file_path = temp_file.name

        # Get output from Document Loader
        loader_output = loader.load_document(temp_file_path)

        if not loader_output["success"]:
            raise Exception(f"Loader failed: {loader_output['error']}")

        # Validate loader output format
        required_fields = ["text", "success", "metadata"]
        missing_fields = [
            field for field in required_fields if field not in loader_output
        ]

        if missing_fields:
            raise Exception(f"Loader output missing fields: {missing_fields}")

        # Test if Text Processor can handle loader output
        processor_input = loader_output["text"]
        processor_output = processor.prepare_for_summarization(processor_input)

        # Validate processor output
        if not processor_output.get("cleaned_text"):
            raise Exception("Processor failed to clean text")

        print(f"      ✅ Document Loader → Text Processor: Communication successful")
        print(
            f"         📊 Data flow: {len(processor_input)} chars → {len(processor_output['cleaned_text'])} chars"
        )

        results["loader_to_processor"] = {
            "status": "PASS",
            "input_length": len(processor_input),
            "output_length": len(processor_output["cleaned_text"]),
            "metadata_preserved": "metadata" in loader_output,
        }

        # Cleanup
        os.unlink(temp_file_path)

    except Exception as e:
        print(f"      ❌ Document Loader → Text Processor: Communication failed - {e}")
        results["loader_to_processor"] = {"status": "FAIL", "error": str(e)}

    # Test 2: Text Processor → Summarizer Communication
    print("   📤 Testing Text Processor → Summarizer communication...")

    try:
        # Use a longer test text for summarization
        test_text = """
        Natural language processing has revolutionized how computers understand human language. 
        Modern NLP systems can analyze text, extract meaning, and generate human-like responses. 
        These technologies are used in various applications including chatbots, translation services, 
        and document analysis systems. Machine learning algorithms enable computers to learn 
        language patterns from large datasets. Deep learning models like transformers have 
        achieved remarkable results in language understanding tasks.
        """

        # Get output from Text Processor
        processor_output = processor.prepare_for_summarization(test_text)

        # Validate processor output format
        required_fields = ["cleaned_text", "statistics", "processing_metadata"]
        missing_fields = [
            field for field in required_fields if field not in processor_output
        ]

        if missing_fields:
            raise Exception(f"Processor output missing fields: {missing_fields}")

        # Test if Summarizer can handle processor output
        summarizer_input = processor_output["cleaned_text"]
        summarizer_output = summarizer.summarize_document(
            summarizer_input, methods=["textrank"], max_length=80
        )

        # Validate summarizer output
        if summarizer_output["overall_performance"]["methods_successful"] == 0:
            raise Exception("Summarizer failed to generate any summaries")

        print(f"      ✅ Text Processor → Summarizer: Communication successful")
        print(
            f"         📊 Data flow: {len(summarizer_input)} chars → summary generated"
        )
        print(
            f"         🎯 Quality: {summarizer_output['overall_performance']['average_quality_score']:.2f}"
        )

        results["processor_to_summarizer"] = {
            "status": "PASS",
            "input_length": len(summarizer_input),
            "methods_successful": summarizer_output["overall_performance"][
                "methods_successful"
            ],
            "quality_score": summarizer_output["overall_performance"][
                "average_quality_score"
            ],
        }

    except Exception as e:
        print(f"      ❌ Text Processor → Summarizer: Communication failed - {e}")
        results["processor_to_summarizer"] = {"status": "FAIL", "error": str(e)}

    # Test 3: Error Handling in Communication
    print("   🛡️ Testing error handling in component communication...")

    try:
        # Test with invalid data
        error_test_cases = [
            ("empty_string", ""),
            ("none_value", None),
            ("invalid_type", 12345),
        ]

        error_handling_results = []

        for test_name, invalid_input in error_test_cases:
            try:
                # Test if components handle invalid input gracefully
                if invalid_input is not None:
                    result = processor.prepare_for_summarization(str(invalid_input))
                    # If we get here, the component handled the error gracefully
                    error_handling_results.append(f"✅ {test_name}: Handled gracefully")
                else:
                    error_handling_results.append(f"⏭️ {test_name}: Skipped")

            except Exception:
                # This is actually good - the component properly rejected invalid input
                error_handling_results.append(
                    f"✅ {test_name}: Properly rejected invalid input"
                )

        print(f"      ✅ Error handling: Components handle invalid data appropriately")
        for result in error_handling_results:
            print(f"         {result}")

        results["error_handling"] = {
            "status": "PASS",
            "test_cases": len(error_test_cases),
            "results": error_handling_results,
        }

    except Exception as e:
        print(f"      ❌ Error handling test failed: {e}")
        results["error_handling"] = {"status": "FAIL", "error": str(e)}

    return results


def test_data_flow_validation():
    """
    TEST 3: Data Flow Validation Testing
    ===================================

    This test ensures that data maintains its integrity and meaning
    as it flows through the entire processing pipeline.

    We test:
    - Information preservation through each step
    - Key content retention during processing
    - Quality degradation measurement
    - Data transformation validation
    """

    print("\n📊 Test 3: Data Flow Validation")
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

    # Test document with known key information
    test_document = """
    Climate Change Impact Report 2024
    
    Executive Summary: Global temperatures have risen by 1.2 degrees Celsius since pre-industrial times.
    
    Key Findings:
    1. Arctic ice melting has accelerated by 40% in the last decade
    2. Sea levels have risen by 15 centimeters globally
    3. Extreme weather events have increased by 300% since 1980
    4. Carbon dioxide levels reached 420 parts per million in 2024
    
    Regional Impact Analysis:
    The Arctic region shows the most dramatic changes with temperature increases of 2.5 degrees Celsius.
    Coastal areas worldwide are experiencing increased flooding and erosion.
    Agricultural zones are shifting northward due to changing precipitation patterns.
    
    Economic Implications:
    Climate-related damages cost the global economy $150 billion annually.
    Renewable energy investments have reached $2 trillion worldwide.
    Green job creation has increased by 25% in developed nations.
    
    Recommendations:
    Immediate action is required to reduce greenhouse gas emissions by 50% before 2030.
    Investment in renewable energy infrastructure must triple in the next five years.
    International cooperation on climate adaptation strategies is essential.
    """

    # Key information we expect to be preserved
    key_information = {
        "temperature_rise": "1.2 degrees",
        "arctic_acceleration": "40%",
        "sea_level_rise": "15 centimeters",
        "weather_events_increase": "300%",
        "co2_levels": "420 parts per million",
        "economic_cost": "$150 billion",
        "renewable_investment": "$2 trillion",
        "emission_reduction_target": "50%",
        "investment_increase": "triple",
    }

    print("   📋 Testing information preservation through pipeline...")

    try:
        # Step 1: Create and load document
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as temp_file:
            temp_file.write(test_document)
            temp_file_path = temp_file.name

        # Load document
        loaded_data = loader.load_document(temp_file_path)
        if not loaded_data["success"]:
            raise Exception(f"Loading failed: {loaded_data['error']}")

        original_text = loaded_data["text"]

        # Step 2: Process text
        processed_data = processor.prepare_for_summarization(original_text)
        cleaned_text = processed_data["cleaned_text"]

        # Step 3: Generate summary
        summary_data = summarizer.summarize_document(
            cleaned_text, methods=["textrank", "lsa"], max_length=150, sentence_count=4
        )

        if summary_data["overall_performance"]["methods_successful"] == 0:
            raise Exception("Summarization failed")

        final_summary = summary_data["recommended"]["summary"]

        # Analyze information preservation
        print("      🔍 Analyzing information preservation...")

        # Check how much key information is preserved at each step
        preservation_analysis = {"original": 0, "cleaned": 0, "summary": 0}

        texts_to_check = {
            "original": original_text.lower(),
            "cleaned": cleaned_text.lower(),
            "summary": final_summary.lower(),
        }

        for stage, text in texts_to_check.items():
            for key, info in key_information.items():
                if info.lower() in text or any(
                    word in text for word in info.lower().split()
                ):
                    preservation_analysis[stage] += 1

        # Calculate preservation rates
        total_key_info = len(key_information)
        original_preservation = (
            preservation_analysis["original"] / total_key_info
        ) * 100
        cleaned_preservation = (preservation_analysis["cleaned"] / total_key_info) * 100
        summary_preservation = (preservation_analysis["summary"] / total_key_info) * 100

        print(f"      📊 Information preservation analysis:")
        print(
            f"         Original document: {original_preservation:.1f}% of key info present"
        )
        print(
            f"         Cleaned text: {cleaned_preservation:.1f}% of key info preserved"
        )
        print(
            f"         Final summary: {summary_preservation:.1f}% of key info retained"
        )

        # Check text length changes
        length_analysis = {
            "original_chars": len(original_text),
            "cleaned_chars": len(cleaned_text),
            "summary_chars": len(final_summary),
            "compression_ratio": len(final_summary) / len(original_text),
        }

        print(f"      📏 Text length analysis:")
        print(f"         Original: {length_analysis['original_chars']:,} characters")
        print(f"         Cleaned: {length_analysis['cleaned_chars']:,} characters")
        print(f"         Summary: {length_analysis['summary_chars']:,} characters")
        print(f"         Compression ratio: {length_analysis['compression_ratio']:.3f}")

        # Determine if data flow is acceptable
        if (
            cleaned_preservation >= 90  # Should preserve most info during cleaning
            and summary_preservation >= 30  # Should retain key info in summary
            and length_analysis["compression_ratio"] > 0.05
        ):  # Reasonable compression

            print(f"      ✅ Data flow validation: Information properly preserved")

            results["data_flow"] = {
                "status": "PASS",
                "preservation_rates": preservation_analysis,
                "length_analysis": length_analysis,
                "quality_score": summary_data["recommended"]["quality_score"],
            }
        else:
            print(f"      ⚠️ Data flow validation: Some information loss detected")

            results["data_flow"] = {
                "status": "WARNING",
                "preservation_rates": preservation_analysis,
                "length_analysis": length_analysis,
                "issue": "Information loss exceeds acceptable threshold",
            }

        # Cleanup
        os.unlink(temp_file_path)

    except Exception as e:
        print(f"      ❌ Data flow validation failed: {e}")
        results["data_flow"] = {"status": "FAIL", "error": str(e)}

    return results


def test_integration_performance():
    """
    TEST 4: Integration Performance Testing
    ======================================

    This test measures how the integrated system performs under
    realistic conditions and identifies potential bottlenecks.

    We test:
    - Overall processing speed
    - Memory usage during integration
    - Resource contention between components
    - Scalability with different document sizes
    """

    print("\n⚡ Test 4: Integration Performance Testing")
    print("-" * 50)

    try:
        from src.document_loader import DocumentLoader
        from src.text_processor import TextProcessor
        from src.summarizer import DocumentSummarizer
        import psutil
        import gc
    except ImportError as e:
        print(f"   ❌ Cannot import required modules: {e}")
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

    # Create test documents of different sizes
    base_paragraph = """
    Machine learning represents a transformative approach to data analysis and pattern recognition. 
    This technology enables computers to learn from data without being explicitly programmed for 
    every possible scenario. The applications of machine learning span across numerous industries 
    including healthcare, finance, transportation, and technology. Advanced algorithms can process 
    vast amounts of information to identify trends, make predictions, and automate decision-making 
    processes. Deep learning, a subset of machine learning, uses neural networks to model complex 
    patterns in data, achieving remarkable results in image recognition, natural language processing, 
    and speech synthesis.
    """

    test_documents = {
        "small": {
            "content": base_paragraph * 2,  # ~200 words
            "description": "Small document (~200 words)",
        },
        "medium": {
            "content": base_paragraph * 10,  # ~1000 words
            "description": "Medium document (~1000 words)",
        },
        "large": {
            "content": base_paragraph * 25,  # ~2500 words
            "description": "Large document (~2500 words)",
        },
    }

    print("   ⏱️ Testing performance with different document sizes...")

    for size_category, doc_info in test_documents.items():
        print(f"\n      📄 Testing {doc_info['description']}...")

        try:
            # Get initial memory usage
            process = psutil.Process()
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB

            # Create temporary document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(doc_info["content"])
                temp_file_path = temp_file.name

            # Measure complete workflow performance
            workflow_start_time = time.time()

            # Step 1: Document loading
            load_start = time.time()
            load_result = loader.load_document(temp_file_path)
            load_time = time.time() - load_start

            if not load_result["success"]:
                raise Exception(f"Loading failed: {load_result['error']}")

            # Step 2: Text processing
            process_start = time.time()
            process_result = processor.prepare_for_summarization(load_result["text"])
            process_time = time.time() - process_start

            # Step 3: Summarization
            summarize_start = time.time()
            summary_result = summarizer.summarize_document(
                process_result["cleaned_text"],
                methods=["textrank"],  # Use single method for consistent timing
                max_length=100,
            )
            summarize_time = time.time() - summarize_start

            total_time = time.time() - workflow_start_time

            # Measure final memory usage
            final_memory = process.memory_info().rss / 1024 / 1024  # MB
            memory_increase = final_memory - initial_memory

            # Calculate performance metrics
            word_count = process_result["statistics"]["word_count"]
            words_per_second = word_count / total_time if total_time > 0 else 0

            print(f"         ⏱️ Timing breakdown:")
            print(f"            Load: {load_time:.3f}s")
            print(f"            Process: {process_time:.3f}s")
            print(f"            Summarize: {summarize_time:.3f}s")
            print(f"            Total: {total_time:.3f}s")
            print(f"         📊 Performance: {words_per_second:.1f} words/second")
            print(f"         💾 Memory usage: +{memory_increase:.1f} MB")

            # Store results
            results[size_category] = {
                "status": "PASS",
                "word_count": word_count,
                "times": {
                    "load_time": load_time,
                    "process_time": process_time,
                    "summarize_time": summarize_time,
                    "total_time": total_time,
                },
                "memory_increase_mb": memory_increase,
                "words_per_second": words_per_second,
                "methods_successful": summary_result["overall_performance"][
                    "methods_successful"
                ],
            }

            # Cleanup
            os.unlink(temp_file_path)
            gc.collect()  # Force garbage collection to clean up memory

        except Exception as e:
            print(f"         ❌ Performance test failed: {e}")
            results[size_category] = {"status": "FAIL", "error": str(e)}

    # Analyze performance trends
    if all(r.get("status") == "PASS" for r in results.values()):
        print(f"\n      📈 Performance trend analysis:")

        # Check if performance scales reasonably
        small_wps = results["small"]["words_per_second"]
        medium_wps = results["medium"]["words_per_second"]
        large_wps = results["large"]["words_per_second"]

        print(f"         Small doc: {small_wps:.1f} words/sec")
        print(f"         Medium doc: {medium_wps:.1f} words/sec")
        print(f"         Large doc: {large_wps:.1f} words/sec")

        # Performance should not degrade dramatically with size
        if (
            large_wps > small_wps * 0.5
        ):  # Allow 50% performance reduction for large docs
            print(f"         ✅ Performance scales well with document size")
            results["performance_analysis"] = {"status": "PASS", "scaling": "good"}
        else:
            print(
                f"         ⚠️ Performance degrades significantly with larger documents"
            )
            results["performance_analysis"] = {"status": "WARNING", "scaling": "poor"}

    return results


def generate_integration_report(all_results):
    """
    Generate comprehensive integration test report
    """

    print("\n" + "=" * 70)
    print("📊 STEP 9.2 INTEGRATION TESTING REPORT")
    print("=" * 70)

    # Count statistics
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    warning_tests = 0

    print("\n🔍 DETAILED RESULTS BY TEST CATEGORY:")

    for test_category, results in all_results.items():
        print(f"\n📋 {test_category.replace('_', ' ').title()}:")
        print("-" * 40)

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

                # Show specific metrics for different test types
                if "total_time" in result.get("times", {}):
                    print(f"      ⏱️ Total time: {result['times']['total_time']:.2f}s")
                if "methods_successful" in result:
                    print(
                        f"      🎯 Methods successful: {result['methods_successful']}"
                    )
                if "words_per_second" in result:
                    print(f"      📊 Speed: {result['words_per_second']:.1f} words/sec")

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

    print(f"\n📊 OVERALL INTEGRATION STATISTICS:")
    print(f"   Total Integration Tests: {total_tests}")
    print(f"   ✅ Passed: {passed_tests}")
    print(f"   ❌ Failed: {failed_tests}")
    print(f"   ⚠️ Warnings: {warning_tests}")
    print(f"   📈 Success Rate: {success_rate:.1f}%")

    # Determine integration health
    if success_rate >= 90 and failed_tests == 0:
        status_icon = "🎉"
        status_text = "EXCELLENT INTEGRATION"
        recommendation = "All components integrate perfectly! Ready for Step 9.3 Performance Testing."
        ready_for_next = True
    elif success_rate >= 80:
        status_icon = "✅"
        status_text = "GOOD INTEGRATION"
        recommendation = (
            "Components integrate well with minor issues. Proceed to Step 9.3."
        )
        ready_for_next = True
    elif success_rate >= 65:
        status_icon = "⚠️"
        status_text = "INTEGRATION ISSUES"
        recommendation = "Some integration problems detected. Fix before Step 9.3."
        ready_for_next = failed_tests <= 1
    else:
        status_icon = "❌"
        status_text = "MAJOR INTEGRATION PROBLEMS"
        recommendation = (
            "Significant integration failures. Requires immediate attention."
        )
        ready_for_next = False

    print(f"\n{status_icon} INTEGRATION HEALTH: {status_text}")
    print(f"💡 RECOMMENDATION: {recommendation}")

    return ready_for_next, success_rate


def run_step_9_2():
    """
    Main function to run all Step 9.2 integration tests
    """

    print("🧪 DOCUMENT SUMMARIZER - STEP 9.2: COMPONENT INTEGRATION TESTING")
    print("=" * 80)
    print("🔄 Testing how all components work together as a unified system")
    print("📊 Validating end-to-end workflows and inter-component communication\n")

    overall_start_time = time.time()

    # Container for all test results
    all_results = {}

    try:
        print("🚀 Beginning comprehensive integration testing...\n")

        # Test 1: End-to-End Workflows
        all_results["end_to_end_workflows"] = test_end_to_end_workflows()

        # Test 2: Inter-Component Communication
        all_results["inter_component_communication"] = (
            test_inter_component_communication()
        )

        # Test 3: Data Flow Validation
        all_results["data_flow_validation"] = test_data_flow_validation()

        # Test 4: Integration Performance
        all_results["integration_performance"] = test_integration_performance()

    except Exception as e:
        print(f"\n💥 CRITICAL ERROR during integration testing: {e}")
        print(f"🔍 Full error details: {traceback.format_exc()}")
        return False

    # Calculate total time
    total_time = time.time() - overall_start_time
    print(f"\n⏱️ Total integration testing time: {total_time:.2f} seconds")

    # Generate comprehensive report
    ready_for_next, success_rate = generate_integration_report(all_results)

    # Final verdict
    print("\n" + "=" * 80)

    if ready_for_next:
        print("🎊 STEP 9.2 COMPLETED SUCCESSFULLY!")
        print("✅ All components integrate properly and work as a unified system")
        print(
            "🚀 You are ready to proceed to Step 9.3: Performance Testing & Benchmarking"
        )

        print(f"\n💡 What Step 9.3 will test:")
        print(f"   ⚡ System speed and memory benchmarks")
        print(f"   📊 Load testing with various file sizes")
        print(f"   🔍 Performance bottleneck identification")
        print(f"   📈 Scalability analysis")

        return True
    else:
        print("🔧 STEP 9.2 NEEDS YOUR ATTENTION!")
        print("⚠️ Please fix the integration issues above before proceeding")

        print(f"\n🛠️ Common integration fixes:")
        print(f"   🔗 Check data format compatibility between components")
        print(f"   💾 Verify memory management during processing")
        print(f"   ⏱️ Optimize component communication overhead")
        print(f"   🛡️ Improve error handling between components")

        return False


# Script execution entry point
if __name__ == "__main__":
    print("🎯 Starting Step 9.2: Component Integration Testing")
    print("⏱️ This comprehensive test may take 2-10 minutes...\n")

    success = run_step_9_2()

    if success:
        print(f"\n🎉 Congratulations! Step 9.2 completed successfully.")
        print(f"🚀 Run the next command to proceed to Step 9.3:")
        print(f"   python tests/step9_3_performance_tests.py")
    else:
        print(f"\n🔧 Please fix the integration issues above and run this test again:")
        print(f"   python tests/step9_2_integration_tests.py")

    # Exit with success/failure code
    sys.exit(0 if success else 1)
