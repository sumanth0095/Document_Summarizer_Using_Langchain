"""
Step 9.7 Part 1/2: Documentation Generator (Basic Docs)
Creates Getting Started, Tutorials, Workflows, API Reference docs.
"""

import os
from pathlib import Path


def write_doc(filename, content):
    docs_path = Path("docs")
    docs_path.mkdir(exist_ok=True)
    with open(docs_path / filename, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Created: {filename}")


def create_getting_started():
    content = """\
# Getting Started with AI Document Summarizer

Welcome! This guide helps you launch and use the app quickly.

## Quickstart
1. Open terminal in project root.
2. Run:
3. Open browser at http://localhost:8501
4. Upload document and get summary.

Explore tutorials and troubleshooting guides for more info.
"""

    write_doc("getting_started.md", content)


def create_tutorials():
    content = """\
# Tutorials

## Uploading Documents
Supported formats: PDF, DOCX, XLSX, PPTX, HTML, MD, TXT.

## Summarization Methods
- TextRank: extractive summarization.
- LSA: topic-based extractive.
- Transformer: abstractive neural summarization.

## Tips
Adjust summary length and quality thresholds.
Try multiple methods for best results.

See API reference for programmatic use.
"""
    write_doc("tutorials.md", content)


def create_workflows():
    content = """\
# Workflows

- Research Papers: Batch process PDFs with TextRank and LSA.
- Business Reports: Quick summaries focusing on action items.
- News Articles: Automated daily digests.
- API: Use REST or Python API for integrations.

Customize parameters per document type for optimal summaries.
"""
    write_doc("workflows.md", content)


def create_api_reference():
    content = """\
# API Reference

## DocumentLoader

## TextProcessor

## DocumentSummarizer

Refer to configuration and troubleshooting docs for setup and error handling.
"""

    write_doc("api_reference.md", content)


def part1_main():
    create_getting_started()
    create_tutorials()
    create_workflows()
    create_api_reference()


"""
Step 9.7 Part 2/2: Documentation Generator (Advanced Docs)
Creates Configuration Reference, Troubleshooting Guide, FAQ; runs all doc creation.
"""

import os
from pathlib import Path


def write_doc(filename, content):
    docs_path = Path("docs")
    docs_path.mkdir(exist_ok=True)
    with open(docs_path / filename, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Created: {filename}")


def create_configuration_reference():
    content = """\
# Configuration Reference

Use JSON config files, environment variables, or CLI flags to tune system behavior.

Sample `config.json` keys:
- summarizer: methods, thresholds, model paths.
- document_loader: supported formats, max file size.
- performance: parallelism, caching, resource limits.

Example env vars:

Refer API docs for code-based config overrides.
"""
    write_doc("configuration_reference.md", content)


def create_troubleshooting():
    content = """\
# Troubleshooting Guide

Common issues:

- Module not found errors: ensure project folder and virtual env.
- File loading failures: check document integrity and format.
- Unicode decode errors: save files as UTF-8.
- Installation issues: install required packages like streamlit, transformers.

Enable verbose logging for detailed diagnostics.
"""
    write_doc("troubleshooting.md", content)


def create_faq():
    content = """\
# FAQ

**What formats?** PDF, DOCX, XLSX, PPTX, HTML, MD, TXT.

**Improve summary?** Try multiple methods and adjust parameters.

**Programmatic usage?** Use Python API or REST endpoints.

**Fix decode errors?** Save all files and scripts as UTF-8.

**Limitations?** Keep inputs under 50MB for best performance.

For support, consult troubleshooting.md.
"""
    write_doc("faq.md", content)


def part2_main():
    create_configuration_reference()
    create_troubleshooting()
    create_faq()


def main():
    print("Starting documentation generation...")
    part1_main()
    part2_main()
    print("All documentation created in ./docs")


if __name__ == "__main__":
    main()
