"""
Advanced Prompt Generator - Gradio Web Interface
Modern, responsive web UI with dark mode, quality metrics, history, and export.

Usage:
    python app.py
    # Opens at http://localhost:7860
"""

import os
import json
import time
from typing import Optional, List, Dict, Any
from datetime import datetime

import gradio as gr
from loguru import logger

from pipeline import PromptEnhancementPipeline


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

APP_TITLE = os.getenv("APP_TITLE", "Advanced Prompt Generator")
APP_DESC = os.getenv("APP_DESC", "Transform weak prompts into elite AI instructions")
API_URL = os.getenv("API_URL", "")  # If set, use API instead of local pipeline
MAX_PROMPT_LENGTH = int(os.getenv("MAX_PROMPT_LENGTH", "10000"))

# Custom dark theme
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate",
).set(
    body_background_fill="*neutral_950",
    body_background_fill_dark="*neutral_950",
    body_text_color="*neutral_100",
    body_text_color_dark="*neutral_100",
    block_background_fill="*neutral_900",
    block_background_fill_dark="*neutral_900",
    block_border_color="*neutral_700",
    block_border_color_dark="*neutral_700",
    block_title_text_color="*neutral_100",
    block_title_text_color_dark="*neutral_100",
    input_background_fill="*neutral_800",
    input_background_fill_dark="*neutral_800",
    input_border_color="*neutral_600",
    input_border_color_dark="*neutral_600",
    button_primary_background_fill="*primary_600",
    button_primary_background_fill_hover="*primary_500",
    button_primary_text_color="white",
    button_secondary_background_fill="*neutral_700",
    button_secondary_background_fill_hover="*neutral_600",
)


# ═══════════════════════════════════════════════════════════════
# PIPELINE INSTANCE
# ═══════════════════════════════════════════════════════════════

pipeline = PromptEnhancementPipeline()


# ═══════════════════════════════════════════════════════════════
# UI COMPONENTS
# ═══════════════════════════════════════════════════════════════

def create_quality_badge(score: float, label: str) -> str:
    """Create a colored badge for quality scores."""
    color = "#22c55e" if score >= 80 else "#f59e0b" if score >= 60 else "#ef4444"
    return f"""
    <div style="display:inline-block; margin:4px; padding:8px 16px; border-radius:8px; 
                background:{color}22; border:1px solid {color}; color:{color}; font-weight:600;">
        {label}: {score:.1f}/100
    </div>
    """


def create_metric_radar(analysis: Dict[str, Any]) -> str:
    """Create a simple HTML bar chart for metrics."""
    metrics = [
        ("Complexity", analysis.get("complexity_score", 0)),
        ("Ambiguity", 100 - analysis.get("ambiguity_score", 0)),  # Invert: lower ambiguity is better
        ("Completeness", analysis.get("completeness_score", 0)),
    ]

    bars = []
    for label, value in metrics:
        color = "#22c55e" if value >= 80 else "#f59e0b" if value >= 60 else "#ef4444"
        bars.append(f"""
        <div style="margin:6px 0;">
            <div style="display:flex; justify-content:space-between; margin-bottom:2px;">
                <span style="color:#e5e7eb; font-size:13px;">{label}</span>
                <span style="color:{color}; font-weight:600; font-size:13px;">{value:.1f}</span>
            </div>
            <div style="background:#374151; border-radius:4px; height:8px; overflow:hidden;">
                <div style="background:{color}; width:{value}%; height:100%; border-radius:4px; transition:width 0.3s;"></div>
            </div>
        </div>
        """)

    return f"""
    <div style="background:#1f2937; border-radius:12px; padding:16px; border:1px solid #374151;">
        <h4 style="color:#e5e7eb; margin:0 0 12px 0; font-size:14px;">Input Analysis</h4>
        {''.join(bars)}
    </div>
    """


def create_history_item(entry: Dict[str, Any]) -> str:
    """Create a history list item."""
    return f"""
    <div style="padding:8px; margin:4px 0; background:#1f2937; border-radius:8px; border:1px solid #374151;">
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="color:#9ca3af; font-size:11px;">{entry['timestamp'][:10]}</span>
            <span style="color:#6366f1; font-size:11px; font-weight:600;">{entry['domain']}</span>
        </div>
        <div style="color:#e5e7eb; font-size:13px; margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">
            {entry['prompt_preview']}
        </div>
        <div style="color:#22c55e; font-size:12px; margin-top:4px;">Q: {entry['quality_score']:.1f}</div>
    </div>
    """


# ═══════════════════════════════════════════════════════════════
# CORE FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def enhance_prompt_ui(prompt: str, domain_override: str, enhancement_level: str) -> tuple:
    """Main enhancement function for Gradio UI."""
    if not prompt or not prompt.strip():
        return (
            "Please enter a prompt to enhance.",
            "",
            "",
            "",
            "",
            "",
            "",
            "<div style='color:#ef4444;'>No prompt provided</div>"
        )

    if len(prompt) > MAX_PROMPT_LENGTH:
        return (
            f"Prompt too long. Maximum {MAX_PROMPT_LENGTH} characters.",
            "",
            "",
            "",
            "",
            "",
            "",
            "<div style='color:#ef4444;'>Prompt exceeds maximum length</div>"
        )

    try:
        options = {}
        if domain_override and domain_override != "Auto-detect":
            options["domain_hint"] = domain_override.lower().replace(" ", "_")

        start_time = time.time()
        result = pipeline.process(prompt, options)
        duration = (time.time() - start_time) * 1000

        if not result.get("success"):
            error_msg = result.get("error", "Unknown error")
            return (
                f"Error: {error_msg}",
                "",
                "",
                "",
                "",
                "",
                "",
                f"<div style='color:#ef4444;'>Error: {error_msg}</div>"
            )

        enhanced = result["enhanced"]
        analysis = result["analysis"]

        # Build outputs
        enhanced_text = enhanced["enhanced_prompt"]

        requirements = "\n".join(f"• {req}" for req in enhanced["requirements"])
        constraints = "\n".join(f"• {con}" for con in enhanced["constraints"])
        output_format = enhanced["output_format"]
        references = "\n".join(f"• {ref}" for ref in enhanced["references"])

        thought_process = []
        for i, task in enumerate(enhanced["thought_process"], 1):
            thought_process.append(
                f"**Subtask {i}**\n"
                f"📋 {task['description']}\n"
                f"🧠 {task['reasoning']}\n"
                f"✅ {task['success_criteria']}\n"
            )
        thought_text = "\n---\n".join(thought_process)

        # Quality badges
        quality_html = f"""
        <div style="margin-bottom:16px;">
            {create_quality_badge(enhanced['quality_score'], 'Quality')}
            {create_quality_badge(enhanced['readability_score'], 'Readability')}
            {create_quality_badge(enhanced['confidence_score'], 'Confidence')}
            <div style="display:inline-block; margin:4px; padding:8px 16px; border-radius:8px; 
                        background:#6366f122; border:1px solid #6366f1; color:#6366f1; font-weight:600;">
                ⏱️ {duration:.0f}ms
            </div>
        </div>
        """

        # Analysis HTML
        analysis_html = create_metric_radar(analysis)

        # Domain/Intent info
        info_html = f"""
        <div style="background:#1f2937; border-radius:12px; padding:16px; border:1px solid #374151; margin-top:12px;">
            <div style="display:grid; grid-template-columns: 1fr 1fr; gap:12px;">
                <div>
                    <span style="color:#9ca3af; font-size:12px;">Domain</span>
                    <div style="color:#e5e7eb; font-weight:600;">{enhanced['domain'].replace('_', ' ').title()}</div>
                </div>
                <div>
                    <span style="color:#9ca3af; font-size:12px;">Intent</span>
                    <div style="color:#e5e7eb; font-weight:600;">{enhanced['intent'].replace('_', ' ').title()}</div>
                </div>
                <div>
                    <span style="color:#9ca3af; font-size:12px;">Words</span>
                    <div style="color:#e5e7eb; font-weight:600;">{analysis['word_count']}</div>
                </div>
                <div>
                    <span style="color:#9ca3af; font-size:12px;">Style</span>
                    <div style="color:#e5e7eb; font-weight:600;">{analysis['language_style'].title()}</div>
                </div>
            </div>
            <div style="margin-top:12px;">
                <span style="color:#9ca3af; font-size:12px;">Keywords</span>
                <div style="color:#e5e7eb; font-size:13px; margin-top:4px;">
                    {', '.join(analysis['keywords'][:8])}
                </div>
            </div>
            {f'<div style="margin-top:12px;"><span style="color:#9ca3af; font-size:12px;">Missing Info</span><div style="color:#f59e0b; font-size:13px; margin-top:4px;">{"; ".join(analysis["missing_info"][:4])}</div></div>' if analysis.get('missing_info') else ''}
        </div>
        """

        full_analysis = analysis_html + info_html

        return (
            enhanced_text,
            requirements,
            constraints,
            output_format,
            references,
            thought_text,
            quality_html,
            full_analysis
        )

    except Exception as e:
        logger.error(f"UI enhancement failed: {e}", exc_info=True)
        return (
            f"Error: {str(e)}",
            "",
            "",
            "",
            "",
            "",
            "",
            f"<div style='color:#ef4444;'>Error: {str(e)}</div>"
        )


def get_history_ui() -> str:
    """Get history for UI display."""
    history = pipeline.get_history()
    if not history:
        return "<div style='color:#9ca3af; text-align:center; padding:20px;'>No history yet</div>"

    items = [create_history_item(entry) for entry in reversed(history[-20:])]
    return f"""
    <div style="max-height:400px; overflow-y:auto;">
        {''.join(items)}
    </div>
    """


def clear_history_ui() -> str:
    """Clear history and return updated view."""
    pipeline.clear_history()
    return "<div style='color:#22c55e; text-align:center; padding:20px;'>History cleared</div>"


def export_markdown(enhanced_text: str, requirements: str, constraints: str,
                    output_format: str, references: str, thought_text: str) -> str:
    """Export enhanced prompt as markdown."""
    if not enhanced_text or enhanced_text.startswith("Error") or enhanced_text.startswith("Please"):
        return "No valid enhanced prompt to export."

    md = f"""# Enhanced Prompt

{enhanced_text}

## Requirements

{requirements}

## Constraints

{constraints}

## Output Format

{output_format}

## References

{references}

## Thought Process

{thought_text}

---
*Generated by Advanced Prompt Generator v1.0.0*
"""
    return md


def export_json(prompt: str, enhanced_text: str, requirements: str, constraints: str,
                output_format: str, references: str, thought_text: str) -> str:
    """Export as JSON string."""
    if not enhanced_text or enhanced_text.startswith("Error") or enhanced_text.startswith("Please"):
        return '{"error": "No valid enhanced prompt to export."}'

    data = {
        "original_prompt": prompt,
        "enhanced_prompt": enhanced_text,
        "requirements": requirements.split("\n") if requirements else [],
        "constraints": constraints.split("\n") if constraints else [],
        "output_format": output_format,
        "references": references.split("\n") if references else [],
        "thought_process": thought_text,
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }
    return json.dumps(data, indent=2, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════
# GRADIO INTERFACE
# ═══════════════════════════════════════════════════════════════

with gr.Blocks(
    theme=theme,
    title=APP_TITLE,
    css="""
    .gradio-container { max-width: 1400px !important; }
    .tabitem { background: #111827 !important; }
    textarea { font-family: 'JetBrains Mono', 'Fira Code', monospace !important; }
    """
) as demo:

    gr.Markdown(f"""
    # 🚀 {APP_TITLE}
    ### {APP_DESC}
    """)

    with gr.Row():
        # Left column: Input
        with gr.Column(scale=1):
            gr.Markdown("### 📝 Input")

            prompt_input = gr.Textbox(
                label="Your Raw Prompt",
                placeholder="Enter a vague or incomplete prompt here...",
                lines=8,
                max_lines=20,
                show_copy_button=True,
                elem_classes=["prompt-input"]
            )

            with gr.Row():
                domain_dropdown = gr.Dropdown(
                    choices=[
                        "Auto-detect", "Coding", "Writing", "Business", "Research",
                        "Marketing", "Cybersecurity", "AI/ML", "Education",
                        "Storytelling", "Data Science", "DevOps", "Legal",
                        "Startup", "Architecture"
                    ],
                    value="Auto-detect",
                    label="Domain Override"
                )
                enhancement_level = gr.Dropdown(
                    choices=["Standard", "Advanced", "Expert"],
                    value="Advanced",
                    label="Enhancement Level"
                )

            with gr.Row():
                enhance_btn = gr.Button("✨ Enhance Prompt", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear", variant="secondary")

            gr.Markdown("---")
            gr.Markdown("### 📊 Analysis")
            analysis_output = gr.HTML(value="<div style='color:#9ca3af; text-align:center; padding:20px;'>Analysis will appear here</div>")

            gr.Markdown("---")
            gr.Markdown("### 📜 History")
            history_output = gr.HTML(value=get_history_ui())
            with gr.Row():
                refresh_history_btn = gr.Button("🔄 Refresh", size="sm")
                clear_history_btn = gr.Button("🗑️ Clear History", size="sm")

        # Right column: Output
        with gr.Column(scale=2):
            gr.Markdown("### 🎯 Enhanced Prompt")
            quality_badge_output = gr.HTML()

            enhanced_output = gr.Textbox(
                label="Enhanced Prompt",
                lines=12,
                max_lines=30,
                show_copy_button=True,
                interactive=False
            )

            with gr.Tabs():
                with gr.TabItem("📋 Requirements"):
                    requirements_output = gr.Textbox(
                        label="Requirements",
                        lines=8,
                        interactive=False,
                        show_copy_button=True
                    )

                with gr.TabItem("🚫 Constraints"):
                    constraints_output = gr.Textbox(
                        label="Constraints",
                        lines=8,
                        interactive=False,
                        show_copy_button=True
                    )

                with gr.TabItem("📐 Output Format"):
                    format_output = gr.Textbox(
                        label="Output Format",
                        lines=8,
                        interactive=False,
                        show_copy_button=True
                    )

                with gr.TabItem("📚 References"):
                    references_output = gr.Textbox(
                        label="Reference Suggestions",
                        lines=8,
                        interactive=False,
                        show_copy_button=True
                    )

                with gr.TabItem("🧠 Thought Process"):
                    thought_output = gr.Textbox(
                        label="Chain-of-Thought Subtasks",
                        lines=10,
                        interactive=False,
                        show_copy_button=True
                    )

                with gr.TabItem("💾 Export"):
                    gr.Markdown("### Export Options")
                    with gr.Row():
                        export_md_btn = gr.Button("📄 Export Markdown", variant="primary")
                        export_json_btn = gr.Button("📊 Export JSON", variant="secondary")

                    export_output = gr.Textbox(
                        label="Export Content",
                        lines=15,
                        interactive=False,
                        show_copy_button=True
                    )

    # Event handlers
    enhance_btn.click(
        fn=enhance_prompt_ui,
        inputs=[prompt_input, domain_dropdown, enhancement_level],
        outputs=[
            enhanced_output,
            requirements_output,
            constraints_output,
            format_output,
            references_output,
            thought_output,
            quality_badge_output,
            analysis_output
        ]
    ).then(
        fn=get_history_ui,
        outputs=[history_output]
    )

    clear_btn.click(
        fn=lambda: ("", "", "", "", "", "", "", "<div style='color:#9ca3af; text-align:center; padding:20px;'>Ready</div>"),
        outputs=[
            enhanced_output,
            requirements_output,
            constraints_output,
            format_output,
            references_output,
            thought_output,
            quality_badge_output,
            analysis_output
        ]
    )

    refresh_history_btn.click(
        fn=get_history_ui,
        outputs=[history_output]
    )

    clear_history_btn.click(
        fn=clear_history_ui,
        outputs=[history_output]
    )

    export_md_btn.click(
        fn=export_markdown,
        inputs=[enhanced_output, requirements_output, constraints_output,
                format_output, references_output, thought_output],
        outputs=[export_output]
    )

    export_json_btn.click(
        fn=export_json,
        inputs=[prompt_input, enhanced_output, requirements_output, constraints_output,
                format_output, references_output, thought_output],
        outputs=[export_output]
    )

    gr.Markdown("""
    ---
    <div style="text-align:center; color:#6b7280; font-size:12px;">
        Advanced Prompt Generator v1.0.0 | Built with ❤️ for AI Engineers
    </div>
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        favicon_path=None
    )
