# Advanced Prompt Generator

> **Production-grade AI Prompt Engineering Platform**  
> Transform weak, vague, or low-quality prompts into highly optimized, structured, context-aware prompts suitable for GPT-5, Claude, Gemini, DeepSeek, Mistral, and open-source LLMs.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Local Setup](#local-setup)
- [Docker Setup](#docker-setup)
- [CLI Usage](#cli-usage)
- [API Usage](#api-usage)
- [Neo-Brutalist Frontend](#neo-brutalist-frontend)
- [Example Requests](#example-requests)
- [Screenshots](#screenshots)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## Overview

The **Advanced Prompt Generator** is an enterprise-grade prompt enhancement engine built in Python. It functions like an elite AI prompt engineering consultancy, analyzing raw user prompts through NLP pipelines, detecting intent and domain automatically, inferring missing context, and generating professionally structured prompts with requirements, constraints, reasoning frameworks, and reference suggestions.

### Key Capabilities

- **NLP Intent Analysis** — Detects user intent, domain, complexity, keywords, entities, ambiguity, and missing information using spaCy, transformers, sentence-transformers, NLTK, and regex heuristics.
- **Prompt Enhancement Engine** — Applies role prompting, structured prompting, chain-of-thought planning, reasoning scaffolds, constraint injection, output formatting, context expansion, domain specialization, and instruction decomposition.
- **AI Quality System** — Scores prompts on readability, structure, clarity, instruction density, and confidence.
- **Domain Specialization** — Supports 14 domains: coding, writing, business, research, marketing, cybersecurity, AI/ML, education, storytelling, data science, DevOps, legal, startup planning, and system architecture.
- **Multi-Interface Deployment** — Local CLI, FastAPI REST service, Gradio web UI, and **Neo-Brutalist HTML/CSS/JS frontend**.

---

## Features

### Core Pipeline
- ✅ **Intent Classification** — 15 intent categories with transformer zero-shot + heuristic fallback
- ✅ **Domain Detection** — Keyword scoring + spaCy similarity + TF-IDF fallback
- ✅ **Entity Extraction** — spaCy NER + regex fallback (emails, URLs, quantities)
- ✅ **Ambiguity Detection** — Vague language markers and specificity scoring
- ✅ **Missing Information Detection** — 9 categories of contextual gaps
- ✅ **Complexity Scoring** — Multi-factor algorithm (length, diversity, technicality, structure)
- ✅ **Completeness Scoring** — Inverse of missing info + ambiguity penalties

### Enhancement Engine
- ✅ **Role Assignment** — Domain-optimized persona selection
- ✅ **Context Expansion** — Inferred best-practice defaults for missing context
- ✅ **Task Decomposition** — Logical breakdown of multi-sentence prompts
- ✅ **Reasoning Frameworks** — Domain-specific methodologies (TDD, CRISP-DM, ADR, IRAC, etc.)
- ✅ **Requirements Generation** — 5-10 specific, actionable requirements per domain
- ✅ **Constraints Injection** — Ethical, legal, technical, and quality constraints
- ✅ **Output Format Specification** — Markdown, code, academic, business, and legal formats
- ✅ **Reference Suggestions** — Curated books, papers, frameworks, and documentation
- ✅ **Thought Process / Subtasks** — Chain-of-thought decomposition with success criteria

### Quality System
- ✅ **Readability Score** — Flesch Reading Ease + heuristic fallback
- ✅ **Structure Score** — Headers, lists, sections, requirements coverage
- ✅ **Clarity Score** — Directive density, quantification, ambiguity penalty
- ✅ **Instruction Density** — Action verb concentration analysis
- ✅ **Confidence Score** — Requirements/constraints coverage verification
- ✅ **Overall Score** — Weighted composite (0-100)

### Interfaces
- ✅ **CLI** — Batch, interactive REPL, stdin/file input, JSON/markdown/text output
- ✅ **FastAPI** — Async REST API with rate limiting, middleware, health checks, metrics, OpenAPI docs
- ✅ **Gradio** — Modern web UI with dark mode, quality metrics, history, copy/download
- ✅ **Neo-Brutalist Frontend** — Pure HTML/CSS/JS, no frameworks, bold brutalist design

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Advanced Prompt Generator                       │
├─────────────────────────────────────────────────────────────────┤
│  Input Layer        │  CLI  │  FastAPI  │  Gradio  │  Frontend   │
├─────────────────────┴───────┴───────────┴──────────┴──────────────┤
│  Orchestration Layer        │  PromptEnhancementPipeline          │
├─────────────────────────────┴───────────────────────────────────┤
│  Analysis Layer    │  PromptAnalyzer  │  IntentDetector         │
├────────────────────┴───────────────────┴────────────────────────┤
│  Enhancement Layer │  PromptEnhancer  │  QualityEvaluator       │
├────────────────────┴───────────────────┴────────────────────────┤
│  Support Layer     │  ReferenceGenerator  │  ThoughtProcessGenerator│
├────────────────────┴───────────────────────┴────────────────────┤
│  Model Manager     │  spaCy  │  Transformers  │  Sentence-Transformers│
│                    │  NLTK   │  scikit-learn  │  textstat              │
└────────────────────┴─────────┴────────────────┴───────────────────┘
```

### Pipeline Flow

1. **Analyze** — Tokenize, extract entities, detect domain/intent, score complexity/ambiguity
2. **Detect** — Classify intent into 15 categories, identify domain from 14 specializations
3. **Extract** — Keywords (TF-IDF + frequency), named entities, ambiguity markers
4. **Build Strategy** — Select role, reasoning framework, output format based on domain+intent
5. **Generate** — Construct enhanced prompt with introduction, task breakdown, requirements, constraints
6. **Score** — Evaluate readability, structure, clarity, density, confidence
7. **Return** — Structured JSON + Markdown output with metadata

---

## Installation

### Prerequisites

- Python 3.11+
- pip or conda
- (Optional) Docker 24.0+

### Clone & Setup

```bash
git clone https://github.com/your-org/advanced-prompt-generator.git
cd advanced-prompt-generator
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Download NLP Models

```bash
# spaCy English model
python -m spacy download en_core_web_sm

# NLTK data (auto-downloaded on first run, or manual)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

---

## Local Setup

### CLI Mode

```bash
# Direct prompt enhancement
python Advancd_Prompt_Generator.py "Write a Python function to sort a list"

# File input with markdown output
python Advancd_Prompt_Generator.py --file input.txt --output result.md --format markdown

# Interactive REPL
python Advancd_Prompt_Generator.py --interactive

# JSON output to stdout
python Advancd_Prompt_Generator.py --file input.txt --format json

# Start FastAPI server from CLI
python Advancd_Prompt_Generator.py --server --port 8000
```

### FastAPI Server (Local)

```bash
pip install -r requirements.txt
uvicorn Docker-FastAPI-app.app.main:app --host 0.0.0.0 --port 8000 --reload
```

Visit: `http://localhost:8000/api/docs` for Swagger UI.  
The neo-brutalist frontend is served at `http://localhost:8000/`.

### Gradio UI (Local)

```bash
cd Gradio-app
pip install -r requirements.txt
python app.py
```

Visit: `http://localhost:7860`

---

## Docker Setup

### Full Stack (FastAPI + Frontend)

```bash
docker build -t prompt-generator .
docker run -p 8000:8000 -e MAX_HISTORY=200 prompt-generator
```

Visit: `http://localhost:8000/` for the neo-brutalist frontend.  
API docs: `http://localhost:8000/api/docs`

### Docker Compose (Full Stack)

```yaml
version: "3.8"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - MAX_HISTORY=200
      - LOG_LEVEL=info
```

---

## CLI Usage

```bash
# Basic enhancement
$ python Advancd_Prompt_Generator.py "Help me write something good about AI"

# With file input and markdown export
$ python Advancd_Prompt_Generator.py -f my_prompt.txt -o enhanced.md --format markdown

# Interactive mode with history
$ python Advancd_Prompt_Generator.py -i
📝 Prompt> Write a blog post about cybersecurity
⚙️  Analyzing and enhancing...
✅ Domain: marketing | Intent: marketing_content
📊 Quality: 87.5/100 | Readability: 82.3/100
...

# Server mode
$ python Advancd_Prompt_Generator.py --server --host 0.0.0.0 --port 8000
```

---

## API Usage

### Health Check

```bash
curl http://localhost:8000/api/health
```

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Metrics

```bash
curl http://localhost:8000/api/metrics
```

**Response:**
```json
{
  "total_requests": 42,
  "average_quality_score": 84.3,
  "domain_distribution": {"coding": 15, "business": 8, ...},
  "uptime_seconds": 3600
}
```

### Enhance Prompt

```bash
curl -X POST http://localhost:8000/api/enhance \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a function to calculate fibonacci",
    "options": {"domain_hint": "coding"}
  }'
```

**Response:**
```json
{
  "success": true,
  "original_prompt": "Write a function to calculate fibonacci",
  "analysis": {
    "domain": "coding",
    "intent": "technical_coding",
    "complexity_score": 45.2,
    "ambiguity_score": 12.5,
    "completeness_score": 68.0,
    "keywords": ["function", "calculate", "fibonacci"],
    "missing_info": ["Output format not specified", "Target audience not defined"]
  },
  "enhanced": {
    "enhanced_prompt": "You are a Senior Software Engineer...",
    "role": "Senior Software Engineer and Principal Code Reviewer",
    "requirements": ["Include error handling...", "Provide code comments..."],
    "constraints": ["Do not use deprecated APIs...", "Do not ignore security..."],
    "output_format": "Provide code in fenced code blocks...",
    "references": ["Clean Code by Robert C. Martin", ...],
    "thought_process": [...],
    "quality_score": 91.2,
    "readability_score": 85.4,
    "confidence_score": 88.0
  },
  "markdown_output": ">>> Enhanced Prompt:\n...",
  "metadata": {
    "version": "1.0.0",
    "timestamp": "2024-01-15T10:30:00Z"
  }
}
```

### Analyze Only

```bash
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum computing to a 10-year-old"}'
```

---

## Neo-Brutalist Frontend

A bold, high-contrast, pure HTML/CSS/JS frontend built with **neo-brutalism** design principles:

- **No frameworks** — Vanilla JS only, no Tailwind, no React, no Vue
- **Bold typography** — Space Grotesk font, uppercase headers, heavy weights
- **Thick borders** — 3px solid black borders everywhere
- **Hard shadows** — 5px offset box shadows with no blur
- **High contrast** — Black, white, and vivid accent colors (coral, teal, yellow, pink, lime, cyan)
- **No gradients** — Flat, solid colors only
- **Visible structure** — Numbered cards, grid layouts, clear hierarchy

### Features

- **Prompt Input** — Large textarea with domain override and enhancement level controls
- **Real-time Analysis** — Complexity, completeness, clarity bars; keywords, missing info, ambiguity markers
- **Quality Badges** — Quality, readability, confidence scores + response time
- **Tabbed Output** — Requirements, constraints, output format, references, thought process
- **Export** — One-click markdown and JSON download
- **History** — Sidebar with recent prompts, scores, and domain labels
- **Loading Animation** — Brutalist progress bar overlay
- **Toast Notifications** — Slide-in status messages
- **Keyboard Shortcut** — Ctrl+Enter to enhance

### File Structure

```
frontend/
├── index.html   — Semantic HTML structure
├── style.css    — Neo-brutalist design system (no frameworks)
└── app.js       — Vanilla JS API client and UI controller
```

### Serving the Frontend

The FastAPI backend automatically serves the frontend:

- `GET /` → `frontend/index.html`
- `GET /static/*` → Static assets (CSS, JS)
- `GET /{any_path}` → SPA fallback to `index.html`
- API routes prefixed with `/api/*`

This means you get a single deployment — the API and frontend run together on port 8000.

---

## Example Requests

### Example 1: Coding

**Input:**
```
Write code for a login system
```

**Output:**
```
>>> Enhanced Prompt:

You are a Senior Software Engineer and Principal Code Reviewer. Your objective is to 
deliver production-quality, well-documented, and optimized code solutions...

## REQUIREMENTS ##
- Include error handling and edge case considerations for all functions.
- Provide code comments explaining non-obvious logic and design decisions.
- Follow language-specific style guides and naming conventions.
- Consider performance implications and Big-O complexity where relevant.
- Address security vectors (injection, XSS, auth, secrets management).

## CONSTRAINTS ##
- Do not use deprecated APIs or libraries without explicit justification and migration path.
- Do not ignore security vulnerabilities (SQL injection, XSS, buffer overflow, SSRF, CSRF).
- Avoid 'magic numbers', hardcoded values, and unparameterized queries without explanation.

## OUTPUT FORMAT ##
Provide code in fenced code blocks with language identifier...

## REFERENCE SUGGESTIONS ##
- Clean Code by Robert C. Martin (Prentice Hall)
- OWASP Secure Coding Practices Quick Reference Guide
- ...

## THOUGHT PROCESS ##
*Subtask 1*
- Description: Decompose functional requirements into atomic operations...
- Reasoning: Understanding data flow and algorithmic requirements prevents architectural debt...
- Success Criteria: Clear list of inputs, outputs, processing steps...
```

### Example 2: Business Strategy

**Input:**
```
How do I grow my SaaS startup?
```

**Output:**
```
>>> Enhanced Prompt:

In your capacity as a Business Strategy Consultant and MBA Advisor, develop actionable, 
data-informed strategic recommendations. The business challenge presented requires market 
acumen, operational insight, and risk-aware decision framing...

## REQUIREMENTS ##
- Ground recommendations in data, market realities, and comparable analysis.
- Identify risks, dependencies, and mitigation strategies explicitly.
- Include actionable next steps with ownership, timeline, and resource estimates.
- Align suggestions with stakeholder value and organizational strategic goals.

## CONSTRAINTS ##
- Do not make unsubstantiated market claims or financial projections without stated assumptions.
- Avoid generic advice that ignores organizational context, culture, and resource constraints.
- Do not recommend illegal, unethical, or anti-competitive practices.

## OUTPUT FORMAT ##
Structure as executive summary followed by detailed analysis...
```

---

## Screenshots

> **Placeholder:** Add screenshots of the neo-brutalist frontend, FastAPI Swagger docs, and CLI output here.

| Neo-Brutalist Frontend | FastAPI Docs | CLI Output |
|------------------------|-------------|------------|
| ![Frontend](docs/screenshots/frontend.png) | ![Swagger](docs/screenshots/swagger.png) | ![CLI](docs/screenshots/cli.png) |

---

## Future Improvements

- [ ] **Redis-backed distributed rate limiting** for multi-instance deployments
- [ ] **Custom model fine-tuning** for intent classification on proprietary datasets
- [ ] **Multi-language support** (Spanish, Chinese, German, French)
- [ ] **A/B testing framework** for prompt variant performance tracking
- [ ] **Vector database integration** for semantic prompt similarity and retrieval
- [ ] **LLM feedback loop** — use GPT-4/Claude to score and iteratively improve generated prompts
- [ ] **Plugin architecture** for custom domain modules and enterprise extensions
- [ ] **WebSocket streaming** for real-time prompt enhancement in collaborative environments
- [ ] **Prompt version control** with diff visualization and rollback
- [ ] **Enterprise SSO** and role-based access control for team deployments

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

**Built with ❤️ by AI Systems Architects**
