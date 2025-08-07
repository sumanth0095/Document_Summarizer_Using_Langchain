"""
Utility functions for Streamlit interface
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, Any, List
import base64
import io


def create_download_link(
    content: str, filename: str, link_text: str = "Download"
) -> str:
    """Create a download link for text content"""

    b64 = base64.b64encode(content.encode()).decode()
    href = (
        f'<a href="data:text/plain;base64,{b64}" download="{filename}">{link_text}</a>'
    )
    return href


def display_processing_status(step: str, progress: int, total_steps: int = 5):
    """Display processing status with progress bar"""

    progress_percentage = (progress / total_steps) * 100

    col1, col2 = st.columns([3, 1])

    with col1:
        st.progress(progress_percentage / 100)

    with col2:
        st.write(f"{progress}/{total_steps}")

    st.write(f"**Current Step:** {step}")


def create_quality_visualization(summaries: Dict[str, Any]) -> go.Figure:
    """Create quality comparison visualization"""

    methods = []
    qualities = []
    times = []

    for method, result in summaries.items():
        if result.get("success", False):
            methods.append(method.title())
            qualities.append(result.get("quality_score", 0))
            times.append(result.get("processing_time", 0))

    fig = go.Figure()

    # Add quality bars
    fig.add_trace(
        go.Bar(
            name="Quality Score",
            x=methods,
            y=qualities,
            yaxis="y",
            marker_color="lightblue",
        )
    )

    # Add processing time line
    fig.add_trace(
        go.Scatter(
            name="Processing Time (s)",
            x=methods,
            y=times,
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="red", width=2),
        )
    )

    # Update layout
    fig.update_layout(
        title="Summary Quality and Processing Time by Method",
        xaxis=dict(title="Method"),
        yaxis=dict(title="Quality Score", side="left", range=[0, 1]),
        yaxis2=dict(title="Processing Time (seconds)", side="right", overlaying="y"),
        legend=dict(x=0.7, y=1),
    )

    return fig


def format_summary_results(results: Dict[str, Any]) -> pd.DataFrame:
    """Format summary results for display"""

    data = []

    for method, result in results["summaries"].items():
        data.append(
            {
                "Method": method.title(),
                "Success": "✅" if result.get("success", False) else "❌",
                "Quality Score": f"{result.get('quality_score', 0):.3f}",
                "Processing Time": f"{result.get('processing_time', 0):.2f}s",
                "Word Count": result.get("word_count", 0),
                "Compression Ratio": f"{result.get('compression_ratio', 0):.3f}",
            }
        )

    return pd.DataFrame(data)


def show_method_details(method: str, result: Dict[str, Any]):
    """Display detailed information for a specific method"""

    if not result.get("success", False):
        st.error(
            f"❌ {method.title()} failed: {result.get('summary', 'Unknown error')}"
        )
        return

    # Summary text
    st.markdown(f"**{method.title()} Summary:**")
    st.write(result["summary"])

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Quality Score", f"{result.get('quality_score', 0):.3f}")

    with col2:
        st.metric("Word Count", result.get("word_count", 0))

    with col3:
        st.metric("Processing Time", f"{result.get('processing_time', 0):.2f}s")

    with col4:
        st.metric("Compression", f"{result.get('compression_ratio', 0):.3f}")

    # Additional method-specific info
    if method == "transformer" and "model_name" in result:
        st.info(f"🤖 Model used: {result['model_name']}")

    if "sentence_count" in result:
        st.info(f"📝 Sentences extracted: {result['sentence_count']}")


def create_performance_dashboard(performance_stats: Dict[str, Any]) -> None:
    """Create performance dashboard"""

    st.markdown("### 📊 System Performance Dashboard")

    # Main metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Summaries", performance_stats.get("total_summaries_processed", 0)
        )

    with col2:
        success_rate = performance_stats.get("success_rate", 0)
        st.metric("Success Rate", f"{success_rate:.1%}")

    with col3:
        avg_time = performance_stats.get("average_processing_time", 0)
        st.metric("Avg Processing Time", f"{avg_time:.2f}s")

    with col4:
        current_model = performance_stats.get("current_model", "Unknown")
        st.metric(
            "Current AI Model",
            current_model.split("/")[-1] if "/" in current_model else current_model,
        )

    # Method usage statistics
    if (
        "model_usage_stats" in performance_stats
        and performance_stats["model_usage_stats"]
    ):
        st.markdown("### 📈 Method Usage Statistics")

        usage_data = performance_stats["model_usage_stats"]
        methods = list(usage_data.keys())
        counts = list(usage_data.values())

        fig = px.pie(
            values=counts,
            names=[m.title() for m in methods],
            title="Method Usage Distribution",
        )

        st.plotly_chart(fig, use_container_width=True)
