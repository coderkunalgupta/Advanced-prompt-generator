#!/usr/bin/env python3
"""
Advanced Prompt Generator - CLI Interface
Production-grade command-line interface for prompt enhancement.

Usage:
    python Advancd_Prompt_Generator.py "Your raw prompt here"
    python Advancd_Prompt_Generator.py --file input.txt --output enhanced.md --format markdown
    python Advancd_Prompt_Generator.py --interactive
    python Advancd_Prompt_Generator.py --server  # Start FastAPI server
"""

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Optional

from loguru import logger

from pipeline import PromptEnhancementPipeline, enhance_prompt


def setup_logging(verbose: bool = False):
    """Configure structured logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=level,
        colorize=True
    )
    logger.add(
        "prompt_generator.log",
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}"
    )


def read_input(source: str) -> str:
    """Read prompt from file, stdin, or direct string."""
    if source == "-":
        logger.info("Reading from stdin...")
        return sys.stdin.read()

    path = Path(source)
    if path.exists():
        logger.info(f"Reading from file: {path}")
        return path.read_text(encoding="utf-8")

    return source


def write_output(data: dict, output_path: Optional[str], fmt: str):
    """Write result to file or stdout."""
    if fmt == "markdown":
        content = data.get("markdown_output", "")
        if not content and data.get("success"):
            content = data["enhanced"]["enhanced_prompt"]
    elif fmt == "json":
        content = json.dumps(data, indent=2, ensure_ascii=False)
    else:
        # Pretty text
        lines = [
            "=" * 70,
            "ADVANCED PROMPT GENERATOR - RESULT",
            "=" * 70,
            f"Original Prompt:\n{data.get('original_prompt', '')}",
            "-" * 70,
        ]
        if data.get("success"):
            enhanced = data["enhanced"]
            lines.extend([
                f"Domain: {enhanced['domain']}",
                f"Intent: {enhanced['intent']}",
                f"Quality Score: {enhanced['quality_score']:.1f}/100",
                f"Readability: {enhanced['readability_score']:.1f}/100",
                f"Confidence: {enhanced['confidence_score']:.1f}/100",
                "-" * 70,
                "ENHANCED PROMPT:",
                enhanced["enhanced_prompt"],
                "-" * 70,
                "REQUIREMENTS:",
            ])
            for req in enhanced["requirements"]:
                lines.append(f"  • {req}")
            lines.append("-" * 70)
            lines.append("CONSTRAINTS:")
            for con in enhanced["constraints"]:
                lines.append(f"  • {con}")
            lines.append("-" * 70)
            lines.append("REFERENCES:")
            for ref in enhanced["references"]:
                lines.append(f"  • {ref}")
            lines.append("-" * 70)
            lines.append("THOUGHT PROCESS:")
            for i, task in enumerate(enhanced["thought_process"], 1):
                lines.append(f"  {i}. {task['description']}")
                lines.append(f"     Reasoning: {task['reasoning']}")
                lines.append(f"     Success: {task['success_criteria']}")
        else:
            lines.append(f"ERROR: {data.get('error', 'Unknown error')}")

        lines.append("=" * 70)
        content = "\n".join(lines)

    if output_path:
        out_path = Path(output_path)
        out_path.write_text(content, encoding="utf-8")
        logger.info(f"Output written to: {out_path.absolute()}")
    else:
        print(content)


def interactive_mode(pipeline: PromptEnhancementPipeline):
    """Interactive REPL for prompt enhancement."""
    print("\n" + "=" * 70)
    print("  ADVANCED PROMPT GENERATOR - INTERACTIVE MODE")
    print("  Type your prompt and press Enter. Type 'quit' to exit.")
    print("  Commands: /history, /clear, /export, /help")
    print("=" * 70 + "\n")

    while True:
        try:
            user_input = input("\n📝 Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if user_input == "/help":
            print("""
Commands:
  /history    - Show recent prompt history
  /clear      - Clear history
  /export     - Export history to JSON
  /help       - Show this help message
  quit/exit/q - Exit the application
            """)
            continue

        if user_input == "/history":
            history = pipeline.get_history()
            if not history:
                print("No history yet.")
            else:
                for i, entry in enumerate(history[-10:], 1):
                    print(f"{i}. [{entry['domain']}] {entry['prompt_preview']} (Q:{entry['quality_score']:.1f})")
            continue

        if user_input == "/clear":
            pipeline.clear_history()
            print("History cleared.")
            continue

        if user_input == "/export":
            history = pipeline.get_history()
            export_path = Path("prompt_history.json")
            export_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"History exported to {export_path.absolute()}")
            continue

        print("\n⚙️  Analyzing and enhancing...\n")
        result = pipeline.process(user_input)

        if result["success"]:
            enhanced = result["enhanced"]
            print(f"✅ Domain: {enhanced['domain']} | Intent: {enhanced['intent']}")
            print(f"📊 Quality: {enhanced['quality_score']:.1f}/100 | Readability: {enhanced['readability_score']:.1f}/100")
            print("\n" + "─" * 70)
            print(enhanced["enhanced_prompt"])
            print("─" * 70)
            print("\n📋 REQUIREMENTS:")
            for req in enhanced["requirements"]:
                print(f"   • {req}")
            print("\n🚫 CONSTRAINTS:")
            for con in enhanced["constraints"]:
                print(f"   • {con}")
            print("\n📚 REFERENCES:")
            for ref in enhanced["references"]:
                print(f"   • {ref}")
        else:
            print(f"❌ Error: {result.get('error', 'Unknown error')}")


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Prompt Generator - Transform weak prompts into elite AI instructions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s "Write a Python function to sort a list"
  %(prog)s --file my_prompt.txt --output result.md --format markdown
  %(prog)s --interactive
  %(prog)s --server --port 8000
        """
    )

    parser.add_argument("prompt", nargs="?", help="Raw prompt text or file path (use - for stdin)")
    parser.add_argument("--file", "-f", dest="input_file", help="Read prompt from file")
    parser.add_argument("--output", "-o", help="Output file path (default: stdout)")
    parser.add_argument("--format", choices=["text", "json", "markdown"], default="text",
                        help="Output format (default: text)")
    parser.add_argument("--interactive", "-i", action="store_true", help="Interactive REPL mode")
    parser.add_argument("--server", "-s", action="store_true", help="Start FastAPI server")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    parser.add_argument("--version", action="version", version="%(prog)s 1.0.0")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.server:
        logger.info(f"Starting FastAPI server on {args.host}:{args.port}")
        try:
            import uvicorn
            uvicorn.run("Docker-FastAPI-app.app.main:app", host=args.host, port=args.port, reload=False)
        except ImportError:
            logger.error("FastAPI/uvicorn not installed. Run: pip install fastapi uvicorn")
            sys.exit(1)
        return

    pipeline = PromptEnhancementPipeline()

    if args.interactive:
        interactive_mode(pipeline)
        return

    # Determine input source
    if args.input_file:
        source = args.input_file
    elif args.prompt:
        source = args.prompt
    else:
        parser.print_help()
        sys.exit(1)

    prompt_text = read_input(source)
    if not prompt_text.strip():
        logger.error("Empty prompt provided")
        sys.exit(1)

    logger.info(f"Processing prompt ({len(prompt_text)} chars)...")
    result = pipeline.process(prompt_text)

    write_output(result, args.output, args.format)

    if not result["success"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
