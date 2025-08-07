"""
Step 9.3: Performance Testing & Benchmarking
===========================================

This module performs comprehensive performance testing to identify bottlenecks,
measure system limits, and validate scalability under realistic conditions.

What this test does:
1. Benchmarks processing speed and memory usage across document sizes
2. Identifies performance bottlenecks in the processing pipeline
3. Tests system behavior under sustained load and stress conditions
4. Analyzes resource usage patterns and scaling characteristics
"""

import sys
import os
import time
import tempfile
from pathlib import Path
import traceback
import psutil
import gc
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Any, Tuple
import json
import statistics

# Add your src directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def test_speed_and_memory_benchmarks():
    """
    TEST 1: Speed and Memory Benchmarks
    ==================================

    This test measures how fast your system processes documents and how much
    memory it uses. We test with documents of increasing complexity to understand
    performance characteristics.

    Key Metrics:
    - Processing speed (words per second)
    - Memory usage before/during/after processing
    - Memory efficiency (MB per 1000 words processed)
    - Processing time breakdown by component
    """

    print("⚡ Test 1: Speed and Memory Benchmarks")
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
        print("   🔧 Initializing components for benchmarking...")
        loader = DocumentLoader()
        processor = TextProcessor()
        summarizer = DocumentSummarizer()
        print("   ✅ Components initialized successfully")
    except Exception as e:
        print(f"   ❌ Component initialization failed: {e}")
        return {"initialization_failed": {"status": "FAIL", "error": str(e)}}

    # Create benchmark documents of different sizes
    base_paragraph = """
    The rapid advancement of artificial intelligence technologies has fundamentally transformed 
    numerous sectors of the global economy. Machine learning algorithms, powered by vast amounts 
    of data and sophisticated computational resources, have achieved remarkable breakthroughs in 
    areas such as natural language processing, computer vision, and predictive analytics. Deep 
    learning neural networks have demonstrated unprecedented capabilities in pattern recognition, 
    enabling applications ranging from autonomous vehicles to medical diagnosis systems. The 
    integration of AI into business processes has led to significant improvements in operational 
    efficiency, cost reduction, and decision-making accuracy across industries including healthcare, 
    finance, manufacturing, and technology services.
    """

    benchmark_documents = {
        "tiny": {
            "content": base_paragraph[:200],  # ~30 words
            "expected_words": 30,
            "description": "Tiny document (30 words)",
        },
        "small": {
            "content": base_paragraph * 2,  # ~150 words
            "expected_words": 150,
            "description": "Small document (150 words)",
        },
        "medium": {
            "content": base_paragraph * 10,  # ~750 words
            "expected_words": 750,
            "description": "Medium document (750 words)",
        },
        "large": {
            "content": base_paragraph * 50,  # ~3,750 words
            "expected_words": 3750,
            "description": "Large document (3,750 words)",
        },
        "xlarge": {
            "content": base_paragraph * 200,  # ~15,000 words
            "expected_words": 15000,
            "description": "Extra Large document (15,000 words)",
        },
    }

    results = {}

    print("   📊 Running benchmarks across document sizes...")

    for size_category, doc_info in benchmark_documents.items():
        print(f"\n      📄 Benchmarking {doc_info['description']}...")

        try:
            # Get initial system state
            process = psutil.Process()
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB
            initial_cpu_times = process.cpu_times()

            # Force garbage collection for clean measurement
            gc.collect()

            # Create temporary document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(doc_info["content"])
                temp_file_path = temp_file.name

            # Start comprehensive timing
            total_start_time = time.time()

            # PHASE 1: Document Loading Benchmark
            print(f"         🔄 Phase 1: Document loading...")
            load_start_time = time.time()
            load_result = loader.load_document(temp_file_path)
            load_end_time = time.time()
            load_duration = load_end_time - load_start_time

            if not load_result["success"]:
                raise Exception(f"Loading failed: {load_result['error']}")

            load_memory = process.memory_info().rss / 1024 / 1024

            # PHASE 2: Text Processing Benchmark
            print(f"         🔄 Phase 2: Text processing...")
            process_start_time = time.time()
            process_result = processor.prepare_for_summarization(load_result["text"])
            process_end_time = time.time()
            process_duration = process_end_time - process_start_time

            if not process_result["cleaned_text"]:
                raise Exception("Text processing failed")

            process_memory = process.memory_info().rss / 1024 / 1024

            # PHASE 3: Summarization Benchmark
            print(f"         🔄 Phase 3: AI summarization...")
            summarize_start_time = time.time()
            summary_result = summarizer.summarize_document(
                process_result["cleaned_text"],
                methods=["textrank", "lsa"],  # Use consistent methods for comparison
                max_length=min(
                    150, doc_info["expected_words"] // 10
                ),  # Scale summary length
                sentence_count=3,
            )
            summarize_end_time = time.time()
            summarize_duration = summarize_end_time - summarize_start_time

            total_end_time = time.time()
            total_duration = total_end_time - total_start_time

            # Final memory measurement
            final_memory = process.memory_info().rss / 1024 / 1024
            final_cpu_times = process.cpu_times()

            # Calculate performance metrics
            actual_word_count = process_result["statistics"]["word_count"]
            words_per_second = (
                actual_word_count / total_duration if total_duration > 0 else 0
            )
            memory_efficiency = (
                (final_memory - initial_memory) / (actual_word_count / 1000)
                if actual_word_count > 0
                else 0
            )

            # CPU usage calculation
            cpu_time_used = (final_cpu_times.user - initial_cpu_times.user) + (
                final_cpu_times.system - initial_cpu_times.system
            )
            cpu_efficiency = cpu_time_used / total_duration if total_duration > 0 else 0

            print(f"         ✅ Benchmark completed successfully")
            print(f"            ⏱️ Total time: {total_duration:.3f}s")
            print(f"            📊 Speed: {words_per_second:.1f} words/second")
            print(
                f"            💾 Memory delta: +{final_memory - initial_memory:.1f} MB"
            )
            print(
                f"            🧠 Memory efficiency: {memory_efficiency:.2f} MB/1000 words"
            )

            # Store detailed results
            results[size_category] = {
                "status": "PASS",
                "document_info": doc_info,
                "word_count": actual_word_count,
                "timing": {
                    "load_time": load_duration,
                    "process_time": process_duration,
                    "summarize_time": summarize_duration,
                    "total_time": total_duration,
                },
                "memory": {
                    "initial_mb": initial_memory,
                    "after_load_mb": load_memory,
                    "after_process_mb": process_memory,
                    "final_mb": final_memory,
                    "peak_usage_mb": final_memory - initial_memory,
                    "efficiency_mb_per_1k_words": memory_efficiency,
                },
                "performance": {
                    "words_per_second": words_per_second,
                    "cpu_efficiency": cpu_efficiency,
                    "summary_quality": summary_result["overall_performance"][
                        "average_quality_score"
                    ],
                },
                "success_metrics": {
                    "methods_successful": summary_result["overall_performance"][
                        "methods_successful"
                    ],
                    "methods_attempted": summary_result["overall_performance"][
                        "methods_attempted"
                    ],
                },
            }

            # Cleanup
            os.unlink(temp_file_path)
            gc.collect()  # Clean up memory for accurate next measurement

        except Exception as e:
            print(f"         ❌ Benchmark failed: {e}")
            results[size_category] = {
                "status": "FAIL",
                "error": str(e),
                "document_info": doc_info,
            }

    # Analyze benchmark trends
    if len([r for r in results.values() if r.get("status") == "PASS"]) >= 3:
        print(f"\n   📈 Performance Trend Analysis:")

        successful_results = {
            k: v for k, v in results.items() if v.get("status") == "PASS"
        }

        # Speed analysis
        speeds = [
            (k, v["performance"]["words_per_second"])
            for k, v in successful_results.items()
        ]
        speeds.sort(key=lambda x: x[1], reverse=True)

        print(f"      🏃 Processing Speed Ranking:")
        for size, speed in speeds:
            print(f"         {size}: {speed:.1f} words/second")

        # Memory efficiency analysis
        efficiencies = [
            (k, v["memory"]["efficiency_mb_per_1k_words"])
            for k, v in successful_results.items()
        ]
        best_efficiency = min(efficiencies, key=lambda x: x[1])

        print(
            f"      💾 Most Memory Efficient: {best_efficiency[0]} ({best_efficiency[1]:.2f} MB/1000 words)"
        )

        # Overall assessment
        if speeds[0][1] > 500:  # More than 500 words/second
            print(f"      🎉 Excellent processing speed detected!")
            results["speed_assessment"] = "excellent"
        elif speeds[0][1] > 200:
            print(f"      ✅ Good processing speed detected")
            results["speed_assessment"] = "good"
        else:
            print(f"      ⚠️ Processing speed may need optimization")
            results["speed_assessment"] = "needs_improvement"

    return results


def test_load_testing_different_sizes():
    """
    TEST 2: Load Testing with Different File Sizes
    ==============================================

    This test evaluates how your system handles documents of various sizes,
    from small notes to large research papers. We measure how performance
    scales and identify size-related breaking points.

    Key Focus Areas:
    - Linear vs exponential scaling behavior
    - Memory usage patterns with document size
    - Processing time scaling characteristics
    - Quality consistency across different sizes
    """

    print("\n📊 Test 2: Load Testing with Different File Sizes")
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

    # Create realistic content for different document types
    content_templates = {
        "email": """
        Subject: Project Update Meeting
        
        Hi team, I wanted to provide a quick update on our current project status. 
        We've made significant progress on the development front and are on track 
        to meet our quarterly deliverables. The testing phase is proceeding well, 
        and we've identified and resolved several key issues. Please review the 
        attached documentation and come prepared with your questions for tomorrow's 
        meeting at 2 PM in Conference Room B.
        
        Best regards,
        Project Manager
        """,
        "article": """
        The Impact of Digital Transformation on Modern Business Operations
        
        Digital transformation has become a critical imperative for organizations 
        across all industries. Companies that successfully adopt digital technologies 
        experience improved operational efficiency, enhanced customer experiences, 
        and increased competitive advantages. This transformation involves the 
        integration of digital technology into all areas of business, fundamentally 
        changing how organizations operate and deliver value to customers.
        
        Key benefits of digital transformation include automated processes, real-time 
        data analytics, improved collaboration tools, and enhanced decision-making 
        capabilities. However, successful implementation requires careful planning, 
        employee training, and significant investment in technology infrastructure.
        
        Organizations must also address challenges such as cybersecurity concerns, 
        data privacy regulations, and the need for continuous adaptation to evolving 
        technologies. The most successful digital transformations are those that 
        focus on customer needs while maintaining operational excellence.
        """,
        "research": """
        Abstract: This study examines the effects of artificial intelligence 
        implementation on organizational productivity and employee satisfaction.
        
        Introduction: The rapid advancement of AI technologies has prompted organizations 
        to evaluate their potential impact on business operations. This research 
        investigates both quantitative performance metrics and qualitative employee 
        feedback to provide a comprehensive analysis of AI adoption outcomes.
        
        Methodology: We conducted a longitudinal study across 50 organizations over 
        18 months, measuring productivity indicators before and after AI implementation. 
        Employee surveys were administered quarterly to assess satisfaction levels 
        and adaptation challenges.
        
        Results: Organizations implementing AI solutions showed an average productivity 
        increase of 23% within the first year. However, employee satisfaction initially 
        decreased by 15% before recovering to baseline levels after 12 months of 
        adaptation and training.
        
        Discussion: The findings suggest that while AI implementation delivers 
        significant productivity benefits, organizations must invest in comprehensive 
        change management and employee development programs to maintain workforce 
        satisfaction and ensure successful adoption.
        
        Conclusion: Strategic AI implementation, coupled with proper employee support, 
        can deliver substantial organizational benefits while maintaining positive 
        workplace dynamics.
        """,
    }

    # Create test documents with realistic scaling
    test_documents = {}

    for doc_type, base_content in content_templates.items():
        for size_multiplier, size_name in [
            (1, "small"),
            (5, "medium"),
            (15, "large"),
            (40, "xlarge"),
        ]:
            doc_key = f"{doc_type}_{size_name}"
            content = base_content * size_multiplier
            word_count = len(content.split())

            test_documents[doc_key] = {
                "content": content,
                "type": doc_type,
                "size": size_name,
                "expected_words": word_count,
                "description": f"{doc_type.title()} ({size_name}, ~{word_count} words)",
            }

    results = {}

    print(f"   📄 Testing {len(test_documents)} documents of varying sizes...")

    # Process each document and measure performance
    for doc_key, doc_info in test_documents.items():
        print(f"\n      🔄 Processing {doc_info['description']}...")

        try:
            # Create temporary document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(doc_info["content"])
                temp_file_path = temp_file.name

            # Measure processing with detailed timing
            start_time = time.time()

            # Load document
            load_start = time.time()
            load_result = loader.load_document(temp_file_path)
            load_time = time.time() - load_start

            if not load_result["success"]:
                raise Exception(f"Loading failed: {load_result['error']}")

            # Process text
            process_start = time.time()
            process_result = processor.prepare_for_summarization(load_result["text"])
            process_time = time.time() - process_start

            # Summarize
            summarize_start = time.time()
            summary_result = summarizer.summarize_document(
                process_result["cleaned_text"],
                methods=["textrank"],  # Use single method for consistent comparison
                max_length=min(120, doc_info["expected_words"] // 10),
            )
            summarize_time = time.time() - summarize_start

            total_time = time.time() - start_time

            # Calculate metrics
            actual_words = process_result["statistics"]["word_count"]
            processing_speed = actual_words / total_time if total_time > 0 else 0

            print(f"         ✅ Processed successfully")
            print(
                f"            ⏱️ Total: {total_time:.2f}s ({processing_speed:.1f} words/sec)"
            )
            print(
                f"            📊 Breakdown: Load={load_time:.2f}s, Process={process_time:.2f}s, Summarize={summarize_time:.2f}s"
            )

            # Store results
            results[doc_key] = {
                "status": "PASS",
                "document_info": doc_info,
                "actual_words": actual_words,
                "timing": {
                    "load_time": load_time,
                    "process_time": process_time,
                    "summarize_time": summarize_time,
                    "total_time": total_time,
                },
                "performance": {
                    "words_per_second": processing_speed,
                    "load_speed": actual_words / load_time if load_time > 0 else 0,
                    "process_speed": (
                        actual_words / process_time if process_time > 0 else 0
                    ),
                    "summarize_speed": (
                        actual_words / summarize_time if summarize_time > 0 else 0
                    ),
                },
                "quality": {
                    "methods_successful": summary_result["overall_performance"][
                        "methods_successful"
                    ],
                    "average_quality": summary_result["overall_performance"][
                        "average_quality_score"
                    ],
                    "readiness_score": process_result["processing_metadata"][
                        "readiness_score"
                    ],
                },
            }

            # Cleanup
            os.unlink(temp_file_path)

        except Exception as e:
            print(f"         ❌ Processing failed: {e}")
            results[doc_key] = {
                "status": "FAIL",
                "error": str(e),
                "document_info": doc_info,
            }

    # Analyze scaling patterns
    successful_results = {k: v for k, v in results.items() if v.get("status") == "PASS"}

    if len(successful_results) >= 6:  # Need sufficient data points
        print(f"\n   📈 Scaling Analysis:")

        # Group by document type and analyze scaling
        for doc_type in ["email", "article", "research"]:
            type_results = {
                k: v
                for k, v in successful_results.items()
                if v["document_info"]["type"] == doc_type
            }

            if len(type_results) >= 3:
                print(f"\n      📄 {doc_type.title()} scaling:")

                # Sort by word count
                sorted_results = sorted(
                    type_results.items(), key=lambda x: x[1]["actual_words"]
                )

                # Calculate scaling efficiency
                baseline_speed = sorted_results[0][1]["performance"]["words_per_second"]

                for doc_key, result in sorted_results:
                    speed = result["performance"]["words_per_second"]
                    efficiency = (
                        (speed / baseline_speed) * 100 if baseline_speed > 0 else 0
                    )
                    size_name = result["document_info"]["size"]
                    words = result["actual_words"]

                    print(
                        f"         {size_name}: {words:,} words, {speed:.1f} w/s ({efficiency:.0f}% efficiency)"
                    )

        # Overall scaling assessment
        all_speeds = [
            v["performance"]["words_per_second"] for v in successful_results.values()
        ]
        speed_variation = (max(all_speeds) - min(all_speeds)) / max(all_speeds) * 100

        if speed_variation < 50:  # Less than 50% variation
            print(
                f"      ✅ Good scaling consistency (±{speed_variation:.1f}% speed variation)"
            )
            results["scaling_assessment"] = "good"
        else:
            print(
                f"      ⚠️ Scaling inconsistency detected (±{speed_variation:.1f}% speed variation)"
            )
            results["scaling_assessment"] = "needs_attention"

    return results


def test_performance_bottleneck_identification():
    """
    TEST 3: Performance Bottleneck Identification
    ============================================

    This test identifies which component of your system becomes the limiting
    factor under different conditions. We measure timing for each stage and
    identify where optimization efforts should be focused.

    Analysis Areas:
    - Component timing breakdown
    - Resource usage by component
    - Bottleneck identification under load
    - Optimization recommendations
    """

    print("\n🔍 Test 3: Performance Bottleneck Identification")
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

    # Create test scenarios that stress different components
    test_scenarios = {
        "simple_text": {
            "content": "This is a simple document. " * 100,  # Simple, repetitive
            "description": "Simple repetitive text (stresses summarizer)",
            "expected_bottleneck": "summarizer",
        },
        "complex_formatting": {
            "content": """
            <html><body><div class="content">
            <h1>Complex Document</h1>
            <p>This document has <strong>complex</strong> <em>formatting</em> 
            with <a href="#">links</a> and various HTML elements.</p>
            <table><tr><td>Table data</td></tr></table>
            <script>var x = 1;</script>
            </div></body></html>
            """
            * 50,  # Complex HTML
            "description": "Complex HTML formatting (stresses loader)",
            "expected_bottleneck": "loader",
        },
        "dense_technical": {
            "content": """
            The quantum mechanical wave function ψ(x,t) satisfies the Schrödinger equation 
            iℏ∂ψ/∂t = Ĥψ, where Ĥ is the Hamiltonian operator. In computational complexity 
            theory, P versus NP problem asks whether every language accepted by a nondeterministic 
            Turing machine in polynomial time is also accepted by a deterministic Turing machine 
            in polynomial time. The gradient descent optimization algorithm uses the iterative 
            formula θ_{n+1} = θ_n - α∇f(θ_n) to minimize the objective function f(θ).
            """
            * 200,  # Dense technical content
            "description": "Dense technical content (stresses processor)",
            "expected_bottleneck": "processor",
        },
    }

    results = {}

    print("   🎯 Analyzing component performance under different conditions...")

    for scenario_name, scenario_info in test_scenarios.items():
        print(f"\n      📄 Testing {scenario_info['description']}...")

        try:
            # Create temporary file with appropriate extension
            file_extension = ".html" if "html" in scenario_info["content"] else ".txt"

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=file_extension, delete=False
            ) as temp_file:
                temp_file.write(scenario_info["content"])
                temp_file_path = temp_file.name

            # Detailed component timing with resource monitoring
            component_timings = {}
            component_memory = {}

            # Get initial system state
            process = psutil.Process()
            initial_memory = process.memory_info().rss / 1024 / 1024

            # COMPONENT 1: Document Loader
            print(f"         🔄 Measuring document loader performance...")
            gc.collect()
            loader_start_memory = process.memory_info().rss / 1024 / 1024
            loader_start_time = time.time()

            load_result = loader.load_document(temp_file_path)

            loader_end_time = time.time()
            loader_end_memory = process.memory_info().rss / 1024 / 1024

            if not load_result["success"]:
                raise Exception(f"Loading failed: {load_result['error']}")

            component_timings["loader"] = loader_end_time - loader_start_time
            component_memory["loader"] = loader_end_memory - loader_start_memory

            # COMPONENT 2: Text Processor
            print(f"         🔄 Measuring text processor performance...")
            gc.collect()
            processor_start_memory = process.memory_info().rss / 1024 / 1024
            processor_start_time = time.time()

            process_result = processor.prepare_for_summarization(load_result["text"])

            processor_end_time = time.time()
            processor_end_memory = process.memory_info().rss / 1024 / 1024

            component_timings["processor"] = processor_end_time - processor_start_time
            component_memory["processor"] = (
                processor_end_memory - processor_start_memory
            )

            # COMPONENT 3: Summarizer
            print(f"         🔄 Measuring summarizer performance...")
            gc.collect()
            summarizer_start_memory = process.memory_info().rss / 1024 / 1024
            summarizer_start_time = time.time()

            summary_result = summarizer.summarize_document(
                process_result["cleaned_text"],
                methods=["textrank"],  # Single method for consistency
                max_length=100,
            )

            summarizer_end_time = time.time()
            summarizer_end_memory = process.memory_info().rss / 1024 / 1024

            component_timings["summarizer"] = (
                summarizer_end_time - summarizer_start_time
            )
            component_memory["summarizer"] = (
                summarizer_end_memory - summarizer_start_memory
            )

            # Analyze bottlenecks
            total_time = sum(component_timings.values())
            bottleneck_component = max(component_timings.items(), key=lambda x: x[1])

            print(f"         📊 Component timing breakdown:")
            for component, timing in component_timings.items():
                percentage = (timing / total_time) * 100 if total_time > 0 else 0
                memory_usage = component_memory[component]
                print(
                    f"            {component}: {timing:.3f}s ({percentage:.1f}%), Mem: +{memory_usage:.1f}MB"
                )

            print(
                f"         🎯 Bottleneck: {bottleneck_component[0]} ({bottleneck_component[1]:.3f}s)"
            )

            # Verify against expected bottleneck
            expected_bottleneck = scenario_info["expected_bottleneck"]
            bottleneck_prediction_correct = (
                bottleneck_component[0] == expected_bottleneck
            )

            if bottleneck_prediction_correct:
                print(f"         ✅ Bottleneck prediction correct!")
            else:
                print(
                    f"         💡 Unexpected bottleneck (expected: {expected_bottleneck})"
                )

            # Store results
            results[scenario_name] = {
                "status": "PASS",
                "scenario_info": scenario_info,
                "component_timings": component_timings,
                "component_memory": component_memory,
                "bottleneck": {
                    "component": bottleneck_component[0],
                    "time": bottleneck_component[1],
                    "percentage": (bottleneck_component[1] / total_time) * 100,
                },
                "prediction_correct": bottleneck_prediction_correct,
                "total_time": total_time,
                "word_count": process_result["statistics"]["word_count"],
            }

            # Cleanup
            os.unlink(temp_file_path)
            gc.collect()

        except Exception as e:
            print(f"         ❌ Bottleneck analysis failed: {e}")
            results[scenario_name] = {
                "status": "FAIL",
                "error": str(e),
                "scenario_info": scenario_info,
            }

    # Generate bottleneck analysis report
    successful_results = {k: v for k, v in results.items() if v.get("status") == "PASS"}

    if len(successful_results) >= 2:
        print(f"\n   📈 Bottleneck Analysis Summary:")

        # Count bottleneck occurrences
        bottleneck_counts = {}
        for result in successful_results.values():
            component = result["bottleneck"]["component"]
            bottleneck_counts[component] = bottleneck_counts.get(component, 0) + 1

        print(
            f"      🎯 Most common bottleneck: {max(bottleneck_counts.items(), key=lambda x: x[1])}"
        )

        # Average component performance
        component_avg_times = {}
        for component in ["loader", "processor", "summarizer"]:
            times = [
                r["component_timings"][component]
                for r in successful_results.values()
                if component in r["component_timings"]
            ]
            if times:
                component_avg_times[component] = statistics.mean(times)

        print(f"      ⏱️ Average component times:")
        for component, avg_time in sorted(
            component_avg_times.items(), key=lambda x: x[1], reverse=True
        ):
            print(f"         {component}: {avg_time:.3f}s average")

        # Optimization recommendations
        slowest_component = max(component_avg_times.items(), key=lambda x: x[1])[0]

        optimization_tips = {
            "loader": "Consider optimizing document parsing, especially for complex formats",
            "processor": "Text processing may benefit from parallel processing or caching",
            "summarizer": "AI model optimization or method selection could improve speed",
        }

        print(
            f"      💡 Optimization recommendation: {optimization_tips.get(slowest_component, 'General optimization needed')}"
        )

        results["analysis"] = {
            "most_common_bottleneck": max(
                bottleneck_counts.items(), key=lambda x: x[1]
            )[0],
            "component_avg_times": component_avg_times,
            "optimization_target": slowest_component,
        }

    return results


def test_resource_usage_analysis():
    """
    TEST 4: Resource Usage Analysis
    ==============================

    This test monitors system resource consumption patterns during processing
    to identify memory leaks, CPU usage spikes, and other resource-related issues.

    Monitoring Areas:
    - Memory usage patterns and potential leaks
    - CPU utilization during processing
    - Resource usage scaling with document complexity
    - System recovery after processing
    """

    print("\n📈 Test 4: Resource Usage Analysis")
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

    # Test resource usage under sustained load
    print("   💾 Monitoring resource usage under sustained processing...")

    try:
        # Create test content
        test_content = (
            """
        Resource usage monitoring test document. This document is designed to test 
        how the system handles memory and CPU resources during sustained processing. 
        We monitor memory allocation, garbage collection patterns, and CPU utilization 
        to identify potential resource leaks or inefficient resource management.
        """
            * 100
        )  # ~2000 words

        process = psutil.Process()
        resource_snapshots = []

        # Baseline measurement
        gc.collect()  # Clean start
        baseline_memory = process.memory_info().rss / 1024 / 1024
        baseline_cpu_percent = process.cpu_percent()

        resource_snapshots.append(
            {
                "phase": "baseline",
                "memory_mb": baseline_memory,
                "cpu_percent": baseline_cpu_percent,
                "timestamp": time.time(),
            }
        )

        print(
            f"      📊 Baseline: {baseline_memory:.1f} MB memory, {baseline_cpu_percent:.1f}% CPU"
        )

        # Process multiple documents to simulate sustained load
        num_iterations = 10
        print(
            f"      🔄 Processing {num_iterations} documents to monitor resource patterns..."
        )

        for i in range(num_iterations):
            iteration_start_time = time.time()

            # Create temporary document
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_file.write(test_content)
                temp_file_path = temp_file.name

            # Process document
            load_result = loader.load_document(temp_file_path)
            if load_result["success"]:
                process_result = processor.prepare_for_summarization(
                    load_result["text"]
                )
                summary_result = summarizer.summarize_document(
                    process_result["cleaned_text"], methods=["textrank"], max_length=80
                )

            # Measure resources after processing
            current_memory = process.memory_info().rss / 1024 / 1024
            current_cpu_percent = process.cpu_percent()

            resource_snapshots.append(
                {
                    "phase": f"iteration_{i+1}",
                    "memory_mb": current_memory,
                    "cpu_percent": current_cpu_percent,
                    "timestamp": time.time(),
                    "processing_time": time.time() - iteration_start_time,
                }
            )

            # Cleanup
            os.unlink(temp_file_path)

            if (i + 1) % 3 == 0:
                print(
                    f"         Iteration {i+1}: {current_memory:.1f} MB (+{current_memory - baseline_memory:.1f})"
                )

        # Final cleanup and measurement
        gc.collect()
        time.sleep(1)  # Allow system to stabilize

        final_memory = process.memory_info().rss / 1024 / 1024
        final_cpu_percent = process.cpu_percent()

        resource_snapshots.append(
            {
                "phase": "final_cleanup",
                "memory_mb": final_memory,
                "cpu_percent": final_cpu_percent,
                "timestamp": time.time(),
            }
        )

        print(
            f"      🏁 Final: {final_memory:.1f} MB memory, {final_cpu_percent:.1f}% CPU"
        )

        # Analyze resource patterns
        memory_values = [snapshot["memory_mb"] for snapshot in resource_snapshots]
        peak_memory = max(memory_values)
        memory_growth = final_memory - baseline_memory

        # Check for memory leaks
        memory_leak_threshold = 50  # MB
        potential_memory_leak = memory_growth > memory_leak_threshold

        # Calculate resource efficiency
        avg_processing_times = [
            s["processing_time"] for s in resource_snapshots if "processing_time" in s
        ]
        avg_processing_time = (
            statistics.mean(avg_processing_times) if avg_processing_times else 0
        )

        print(f"\n      📈 Resource Usage Analysis:")
        print(f"         Peak memory usage: {peak_memory:.1f} MB")
        print(f"         Memory growth: +{memory_growth:.1f} MB")
        print(f"         Average processing time: {avg_processing_time:.3f}s")

        if potential_memory_leak:
            print(f"         ⚠️ Potential memory leak detected!")
            leak_status = "warning"
        else:
            print(f"         ✅ Memory usage appears stable")
            leak_status = "good"

        # Memory efficiency analysis
        memory_per_iteration = (
            memory_growth / num_iterations if num_iterations > 0 else 0
        )

        if memory_per_iteration < 2:  # Less than 2MB per document
            efficiency_status = "excellent"
            print(
                f"         🎉 Excellent memory efficiency ({memory_per_iteration:.2f} MB/document)"
            )
        elif memory_per_iteration < 5:
            efficiency_status = "good"
            print(
                f"         ✅ Good memory efficiency ({memory_per_iteration:.2f} MB/document)"
            )
        else:
            efficiency_status = "needs_improvement"
            print(
                f"         ⚠️ Memory efficiency could be improved ({memory_per_iteration:.2f} MB/document)"
            )

        results["sustained_load"] = {
            "status": "PASS",
            "resource_snapshots": resource_snapshots,
            "metrics": {
                "baseline_memory_mb": baseline_memory,
                "peak_memory_mb": peak_memory,
                "final_memory_mb": final_memory,
                "memory_growth_mb": memory_growth,
                "memory_per_iteration_mb": memory_per_iteration,
                "avg_processing_time_s": avg_processing_time,
            },
            "analysis": {
                "potential_memory_leak": potential_memory_leak,
                "leak_status": leak_status,
                "efficiency_status": efficiency_status,
                "iterations_completed": num_iterations,
            },
        }

    except Exception as e:
        print(f"      ❌ Resource usage analysis failed: {e}")
        results["sustained_load"] = {"status": "FAIL", "error": str(e)}

    # Test memory recovery
    print(f"\n   🔄 Testing memory recovery patterns...")

    try:
        gc.collect()
        recovery_start_memory = process.memory_info().rss / 1024 / 1024

        # Wait for potential delayed cleanup
        time.sleep(2)
        gc.collect()

        recovery_end_memory = process.memory_info().rss / 1024 / 1024
        memory_recovered = recovery_start_memory - recovery_end_memory

        print(f"      📊 Memory recovery: {memory_recovered:.1f} MB freed")

        if memory_recovered > 0:
            print(f"      ✅ System successfully recovered memory")
            recovery_status = "good"
        else:
            print(f"      💡 No significant memory recovery detected")
            recovery_status = "stable"

        results["memory_recovery"] = {
            "status": "PASS",
            "memory_before_recovery_mb": recovery_start_memory,
            "memory_after_recovery_mb": recovery_end_memory,
            "memory_recovered_mb": memory_recovered,
            "recovery_status": recovery_status,
        }

    except Exception as e:
        print(f"      ❌ Memory recovery test failed: {e}")
        results["memory_recovery"] = {"status": "FAIL", "error": str(e)}

    return results


def generate_performance_report(all_results):
    """
    Generate comprehensive performance analysis report
    """

    print("\n" + "=" * 80)
    print("📊 STEP 9.3 PERFORMANCE TESTING & BENCHMARKING REPORT")
    print("=" * 80)

    # Performance summary statistics
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    warning_tests = 0

    performance_insights = []

    print("\n🔍 DETAILED PERFORMANCE ANALYSIS:")

    for test_category, results in all_results.items():
        print(f"\n📋 {test_category.replace('_', ' ').title()}:")
        print("-" * 50)

        if not isinstance(results, dict):
            continue

        category_passed = 0
        category_total = 0

        for test_name, result in results.items():
            if not isinstance(result, dict):
                continue

            status = result.get("status", "UNKNOWN")
            category_total += 1
            total_tests += 1

            if status == "PASS":
                category_passed += 1
                passed_tests += 1
                print(f"   ✅ {test_name}: PASSED")

                # Show performance-specific metrics
                if "performance" in result:
                    perf = result["performance"]
                    if "words_per_second" in perf:
                        print(
                            f"      ⚡ Speed: {perf['words_per_second']:.1f} words/second"
                        )

                if "bottleneck" in result:
                    bottleneck = result["bottleneck"]
                    print(
                        f"      🎯 Bottleneck: {bottleneck['component']} ({bottleneck['percentage']:.1f}%)"
                    )

                if "analysis" in result:
                    analysis = result["analysis"]
                    if "efficiency_status" in analysis:
                        print(f"      📊 Efficiency: {analysis['efficiency_status']}")

            elif status == "FAIL":
                failed_tests += 1
                print(f"   ❌ {test_name}: FAILED")
                print(f"      🔍 Error: {result.get('error', 'Unknown error')}")

            elif status == "WARNING":
                warning_tests += 1
                print(f"   ⚠️ {test_name}: WARNING")
                print(f"      💡 Issue: {result.get('issue', 'Unknown issue')}")

        # Category performance summary
        if category_total > 0:
            category_success_rate = (category_passed / category_total) * 100
            print(
                f"   📊 Category Success Rate: {category_success_rate:.1f}% ({category_passed}/{category_total})"
            )

    # Overall performance statistics
    success_rate = (passed_tests / total_tests) * 100 if total_tests > 0 else 0

    print(f"\n📊 OVERALL PERFORMANCE STATISTICS:")
    print(f"   Total Performance Tests: {total_tests}")
    print(f"   ✅ Passed: {passed_tests}")
    print(f"   ❌ Failed: {failed_tests}")
    print(f"   ⚠️ Warnings: {warning_tests}")
    print(f"   📈 Success Rate: {success_rate:.1f}%")

    # Performance insights and recommendations
    print(f"\n💡 PERFORMANCE INSIGHTS & RECOMMENDATIONS:")

    # Speed analysis
    if "speed_and_memory_benchmarks" in all_results:
        benchmark_results = all_results["speed_and_memory_benchmarks"]
        successful_benchmarks = {
            k: v
            for k, v in benchmark_results.items()
            if isinstance(v, dict) and v.get("status") == "PASS"
        }

        if successful_benchmarks:
            speeds = [
                v["performance"]["words_per_second"]
                for v in successful_benchmarks.values()
            ]
            avg_speed = statistics.mean(speeds)
            max_speed = max(speeds)

            print(f"   ⚡ Processing Speed Analysis:")
            print(f"      Average: {avg_speed:.1f} words/second")
            print(f"      Peak: {max_speed:.1f} words/second")

            if avg_speed > 1000:
                print(f"      🎉 Excellent processing speed!")
                performance_insights.append("High-performance processing achieved")
            elif avg_speed > 500:
                print(f"      ✅ Good processing speed")
                performance_insights.append("Solid processing performance")
            else:
                print(f"      💡 Processing speed could be optimized")
                performance_insights.append("Consider performance optimization")

    # Bottleneck analysis
    if "bottleneck_identification" in all_results:
        bottleneck_results = all_results["bottleneck_identification"]
        if "analysis" in bottleneck_results:
            analysis = bottleneck_results["analysis"]
            if "optimization_target" in analysis:
                target = analysis["optimization_target"]
                print(f"   🎯 Optimization Target: {target}")
                performance_insights.append(f"Focus optimization efforts on {target}")

    # Resource usage analysis
    if "resource_usage_analysis" in all_results:
        resource_results = all_results["resource_usage_analysis"]
        if (
            "sustained_load" in resource_results
            and resource_results["sustained_load"].get("status") == "PASS"
        ):
            analysis = resource_results["sustained_load"]["analysis"]

            print(f"   💾 Memory Management:")
            print(f"      Efficiency: {analysis['efficiency_status']}")
            print(f"      Leak Detection: {analysis['leak_status']}")

            if analysis.get("potential_memory_leak"):
                performance_insights.append("Investigate potential memory leaks")
            else:
                performance_insights.append("Memory management appears stable")

    # Determine overall performance health
    if success_rate >= 90 and failed_tests == 0:
        health_status = "EXCELLENT PERFORMANCE"
        health_icon = "🎉"
        recommendation = "System performance is outstanding! Ready for Step 9.4 Error Handling Testing."
        ready_for_next = True
    elif success_rate >= 75:
        health_status = "GOOD PERFORMANCE"
        health_icon = "✅"
        recommendation = "System performance is solid with minor optimization opportunities. Proceed to Step 9.4."
        ready_for_next = True
    elif success_rate >= 60:
        health_status = "ACCEPTABLE PERFORMANCE"
        health_icon = "⚠️"
        recommendation = (
            "Performance is acceptable but optimization is recommended before Step 9.4."
        )
        ready_for_next = failed_tests <= 1
    else:
        health_status = "PERFORMANCE ISSUES"
        health_icon = "❌"
        recommendation = "Significant performance problems detected. Address issues before proceeding."
        ready_for_next = False

    print(f"\n{health_icon} PERFORMANCE HEALTH: {health_status}")
    print(f"💡 RECOMMENDATION: {recommendation}")

    # Show key insights
    if performance_insights:
        print(f"\n🔍 KEY INSIGHTS:")
        for insight in performance_insights[:5]:  # Show top 5 insights
            print(f"   • {insight}")

    return ready_for_next, success_rate


def run_step_9_3():
    """
    Main function to run all Step 9.3 performance tests
    """

    print("⚡ DOCUMENT SUMMARIZER - STEP 9.3: PERFORMANCE TESTING & BENCHMARKING")
    print("=" * 90)
    print("🔍 Stress-testing system performance under various conditions")
    print("📊 Identifying bottlenecks and measuring scalability characteristics\n")

    overall_start_time = time.time()

    # Container for all test results
    all_results = {}

    try:
        print("🚀 Beginning comprehensive performance testing...\n")

        # Test 1: Speed and Memory Benchmarks
        all_results["speed_and_memory_benchmarks"] = test_speed_and_memory_benchmarks()

        # Test 2: Load Testing with Different Sizes
        all_results["load_testing_different_sizes"] = (
            test_load_testing_different_sizes()
        )

        # Test 3: Performance Bottleneck Identification
        all_results["bottleneck_identification"] = (
            test_performance_bottleneck_identification()
        )

        # Test 4: Resource Usage Analysis
        all_results["resource_usage_analysis"] = test_resource_usage_analysis()

    except Exception as e:
        print(f"\n💥 CRITICAL ERROR during performance testing: {e}")
        print(f"🔍 Full error details: {traceback.format_exc()}")
        return False

    # Calculate total time
    total_time = time.time() - overall_start_time
    print(f"\n⏱️ Total performance testing time: {total_time:.2f} seconds")

    # Generate comprehensive report
    ready_for_next, success_rate = generate_performance_report(all_results)

    # Final verdict
    print("\n" + "=" * 90)

    if ready_for_next:
        print("🎊 STEP 9.3 COMPLETED SUCCESSFULLY!")
        print("✅ System performance validated and bottlenecks identified")
        print(
            "🚀 You are ready to proceed to Step 9.4: Error Handling & Edge Case Testing"
        )

        print(f"\n💡 What Step 9.4 will test:")
        print(f"   🛡️ Invalid input handling and graceful degradation")
        print(f"   🔥 System behavior under failure conditions")
        print(f"   🧪 Edge cases and boundary condition testing")
        print(f"   🔧 Error recovery and system resilience")

        return True
    else:
        print("🔧 STEP 9.3 NEEDS PERFORMANCE OPTIMIZATION!")
        print("⚠️ Please address the performance issues above before proceeding")

        print(f"\n🛠️ Performance optimization tips:")
        print(f"   ⚡ Optimize the slowest component identified in bottleneck analysis")
        print(f"   💾 Address any memory leaks or inefficient memory usage")
        print(f"   📊 Consider implementing caching for frequently processed content")
        print(f"   🔄 Optimize algorithms for better scaling with document size")

        return False


# Script execution entry point
if __name__ == "__main__":
    print("🎯 Starting Step 9.3: Performance Testing & Benchmarking")
    print("⏱️ This comprehensive performance test may take 5-15 minutes...\n")

    success = run_step_9_3()

    if success:
        print(f"\n🎉 Congratulations! Step 9.3 completed successfully.")
        print(f"🚀 Run the next command to proceed to Step 9.4:")
        print(f"   python tests/step9_4_error_handling_tests.py")
    else:
        print(f"\n🔧 Please optimize performance issues above and run this test again:")
        print(f"   python tests/step9_3_performance_tests.py")

    # Exit with success/failure code
    sys.exit(0 if success else 1)
