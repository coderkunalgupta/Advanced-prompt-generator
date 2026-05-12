"""
Advanced Prompt Generator - Core Pipeline
Production-grade NLP prompt enhancement engine.

Architecture:
    - ModelManager: Thread-safe singleton for lazy-loading NLP models
    - PromptAnalyzer: NLP-based intent, domain, entity, ambiguity analysis
    - PromptEnhancer: Core transformation engine
    - QualityEvaluator: Multi-dimensional prompt quality scoring
    - ReferenceGenerator: Domain-curated reference suggestions
    - ThoughtProcessGenerator: Chain-of-thought subtask generation
    - PromptEnhancementPipeline: Orchestration layer
"""

import os
import re
import json
import math
import hashlib
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from collections import Counter
from functools import lru_cache
from datetime import datetime
import threading

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from loguru import logger

# ── Optional NLP libraries with graceful degradation ──
SPACY_AVAILABLE = False
TRANSFORMERS_AVAILABLE = False
SENTENCE_TRANSFORMERS_AVAILABLE = False
NLTK_AVAILABLE = False
TEXTSTAT_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    pass

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    pass

try:
    import nltk
    from nltk.tokenize import sent_tokenize, word_tokenize
    from nltk.corpus import stopwords
    NLTK_AVAILABLE = True
except ImportError:
    pass

try:
    import textstat
    TEXTSTAT_AVAILABLE = True
except ImportError:
    pass


# ═══════════════════════════════════════════════════════════════
# KNOWLEDGE BASE
# ═══════════════════════════════════════════════════════════════

DOMAIN_KEYWORDS = {
    "coding": [
        "code", "program", "function", "algorithm", "debug", "python", "javascript",
        "typescript", "java", "c++", "rust", "go", "api", "software", "development",
        "bug", "refactor", "class", "module", "library", "framework", "backend",
        "frontend", "fullstack", "dev", "repository", "git", "pull request", "ci",
        "unit test", "integration test", "compiler", "runtime", "sdk", "cli"
    ],
    "writing": [
        "write", "essay", "article", "blog", "story", "content", "draft", "narrative",
        "creative", "copy", "editorial", "manuscript", "novel", "poem", "screenplay",
        "script", "journalism", "op-ed", "whitepaper", "proposal", "memoir", "biography"
    ],
    "business": [
        "business", "strategy", "market", "revenue", "profit", "stakeholder", "kpi",
        "roi", "executive", "management", "operations", "supply chain", "logistics",
        "merger", "acquisition", "due diligence", "board", "c-suite", "corporate",
        "enterprise", "b2b", "b2c", "saas", "p&l", "balance sheet", "cash flow"
    ],
    "research": [
        "research", "study", "paper", "hypothesis", "experiment", "literature",
        "academic", "journal", "methodology", "findings", "peer review", "thesis",
        "dissertation", "qualitative", "quantitative", "meta-analysis", "systematic review",
        "survey", "interview", "observation", "ethnography", "phenomenology"
    ],
    "marketing": [
        "marketing", "campaign", "seo", "conversion", "funnel", "brand", "audience",
        "lead", "advertising", "promotion", "social media", "ppc", "ctr", "cpc",
        "retargeting", "influencer", "affiliate", "content marketing", "growth hacking",
        "product launch", "go-to-market", "positioning", "messaging", "persona"
    ],
    "cybersecurity": [
        "security", "vulnerability", "threat", "attack", "penetration", "malware",
        "encryption", "firewall", "compliance", "soc2", "owasp", "cve", "exploit",
        "zero-day", "ransomware", "phishing", "ddos", "siem", "ids", "ips",
        "cryptography", "hash", "salt", "oauth", "jwt", "mfa", "zero trust"
    ],
    "ai_ml": [
        "machine learning", "neural network", "model", "training", "dataset", "llm",
        "ai", "deep learning", "classification", "regression", "nlp", "computer vision",
        "reinforcement learning", "transformer", "bert", "gpt", "cnn", "rnn", "lstm",
        "fine-tuning", "inference", "embedding", "vector", "clustering", "anomaly detection"
    ],
    "education": [
        "teach", "lesson", "curriculum", "student", "learning", "course", "tutorial",
        "pedagogy", "assessment", "syllabus", "rubric", "outcome", "objective",
        "competency", "accreditation", "e-learning", "mooc", "lms", "scorm",
        "andragogy", "bloom", "constructivism", "differentiation", "scaffolding"
    ],
    "storytelling": [
        "story", "character", "plot", "dialogue", "scene", "fiction", "novel",
        "screenplay", "narrative arc", "worldbuilding", "protagonist", "antagonist",
        "conflict", "climax", "resolution", "foreshadowing", "theme", "motif",
        "pov", "voice", "pacing", "subplot", "backstory", "flashback", "epilogue"
    ],
    "data_science": [
        "data", "analysis", "visualization", "pandas", "sql", "statistics",
        "correlation", "regression", "eda", "dashboard", "jupyter", "tableau",
        "powerbi", "etl", "pipeline", "feature engineering", "dimensionality",
        "hypothesis testing", "p-value", "confidence interval", "bayesian", "ab test"
    ],
    "devops": [
        "docker", "kubernetes", "ci/cd", "deployment", "infrastructure", "terraform",
        "ansible", "pipeline", "monitoring", "observability", "helm", "argo",
        "prometheus", "grafana", "elk", "jenkins", "github actions", "gitlab ci",
        "sre", "sla", "slo", "error budget", "canary", "blue-green", "rollback"
    ],
    "legal": [
        "contract", "clause", "legal", "compliance", "regulation", "liability",
        "jurisdiction", "nda", "terms of service", "gdpr", "ccpa", "hipaa",
        "intellectual property", "patent", "trademark", "copyright", "litigation",
        "arbitration", "mediation", "indemnification", "warranty", "force majeure"
    ],
    "startup": [
        "startup", "pitch", "mvp", "funding", "investor", "venture", "business model",
        "traction", "burn rate", "runway", "seed", "series a", "series b",
        "unicorn", "exit", "ipo", "acquisition", "product-market fit", "lean",
        "canvas", "okr", "kpi", "growth rate", "churn", "ltv", "cac", "nrr"
    ],
    "architecture": [
        "system design", "microservices", "database", "scalability", "latency",
        "throughput", "api gateway", "event-driven", "cqrs", "event sourcing",
        "saga", "circuit breaker", "bulkhead", "rate limiting", "sharding",
        "replication", "cap theorem", "acid", "base", "orm", "cache", "cdn"
    ]
}

INTENT_CATEGORIES = [
    "creative_writing", "technical_coding", "analytical_research",
    "business_strategy", "instructional_howto", "explanatory_learning",
    "problem_solving", "data_analysis", "marketing_content",
    "cybersecurity_audit", "legal_drafting", "devops_automation",
    "startup_planning", "system_architecture", "general_conversation"
]

DOMAIN_ROLES = {
    "coding": "Senior Software Engineer and Principal Code Reviewer",
    "writing": "Professional Content Strategist and Editorial Director",
    "business": "Business Strategy Consultant and MBA Advisor",
    "research": "Research Methodologist and Peer Review Coordinator",
    "marketing": "Growth Marketing Director and CMO Advisor",
    "cybersecurity": "CISO and Security Architecture Consultant",
    "ai_ml": "Principal AI/ML Research Scientist",
    "education": "Instructional Design Expert and Curriculum Architect",
    "storytelling": "Award-Winning Narrative Designer and Story Consultant",
    "data_science": "Lead Data Scientist and Analytics Director",
    "devops": "Platform Engineering Lead and SRE Architect",
    "legal": "Senior Legal Counsel and Compliance Specialist",
    "startup": "Serial Entrepreneur and VC Advisor",
    "architecture": "Staff Systems Architect and Technical Fellow",
    "general": "Elite Prompt Engineering Specialist and AI Consultant"
}

DOMAIN_REFERENCES = {
    "coding": [
        "Clean Code by Robert C. Martin (Prentice Hall)",
        "The Pragmatic Programmer by Hunt & Thomas (Addison-Wesley)",
        "Design Patterns: Elements of Reusable Object-Oriented Software (GoF)",
        "Google Python Style Guide",
        "OWASP Secure Coding Practices Quick Reference Guide",
        "Refactoring by Martin Fowler (2nd Edition)",
        "Code Complete by Steve McConnell (Microsoft Press)"
    ],
    "writing": [
        "On Writing Well by William Zinsser (Harper Perennial)",
        "The Elements of Style by Strunk & White (Pearson)",
        "Bird by Bird by Anne Lamott (Anchor Books)",
        "The Sense of Style by Steven Pinker (Viking)",
        "Contently's Content Marketing Strategy Guide",
        "Everybody Writes by Ann Handley (Wiley)"
    ],
    "business": [
        "Good to Great by Jim Collins (HarperBusiness)",
        "The Lean Startup by Eric Ries (Crown Business)",
        "Blue Ocean Strategy by Kim & Mauborgne (HBR Press)",
        "Competitive Strategy by Michael Porter (Free Press)",
        "The Innovator's Dilemma by Clayton Christensen (HBR Press)",
        "McKinsey 7-S Framework (Waterman & Peters)"
    ],
    "research": [
        "The Craft of Research by Booth et al. (University of Chicago Press)",
        "APA Publication Manual (7th Edition)",
        "PRISMA Guidelines for Systematic Reviews",
        "The Literature Review by Machi & McEvoy (Corwin)",
        "Google Scholar Research Methodologies",
        "Research Design by John W. Creswell (SAGE)"
    ],
    "marketing": [
        "Influence by Robert Cialdini (Harper Business)",
        "Contagious by Jonah Berger (Simon & Schuster)",
        "HubSpot Inbound Marketing Certification",
        "Google Analytics 4 Documentation",
        "Positioning by Ries & Trout (McGraw-Hill)",
        "Made to Stick by Heath Brothers (Random House)"
    ],
    "cybersecurity": [
        "NIST Cybersecurity Framework v1.1",
        "OWASP Top 10 (2021 Edition)",
        "The Web Application Hacker's Handbook (Stuttard & Pinto)",
        "MITRE ATT&CK Framework",
        "Hacking: The Art of Exploitation by Erickson (No Starch Press)",
        "The Tangled Web by Michal Zalewski (No Starch Press)"
    ],
    "ai_ml": [
        "Deep Learning by Goodfellow, Bengio & Courville (MIT Press)",
        "Pattern Recognition and Machine Learning by Bishop (Springer)",
        "Hugging Face Transformers Documentation",
        "Papers With Code State-of-the-Art",
        "The Hundred-Page Machine Learning Book by Burkov",
        "Hands-On Machine Learning by Aurélien Géron (O'Reilly)"
    ],
    "education": [
        "Understanding by Design by Wiggins & McTighe (ASCD)",
        "Bloom's Taxonomy (Revised Edition)",
        "ADDIE Instructional Design Model",
        "Universal Design for Learning (UDL) Guidelines (CAST)",
        "The Adult Learner by Knowles et al. (Routledge)",
        "Design for How People Learn by Julie Dirksen (New Riders)"
    ],
    "storytelling": [
        "The Hero with a Thousand Faces by Joseph Campbell (New World Library)",
        "Save the Cat! by Blake Snyder (Michael Wiese Productions)",
        "Story by Robert McKee (Regan Books)",
        "The Anatomy of Story by John Truby (Faber & Faber)",
        "Writing Fiction by Janet Burroway (University of Chicago Press)",
        "The Writer's Journey by Christopher Vogler (Michael Wiese)"
    ],
    "data_science": [
        "Python for Data Analysis by Wes McKinney (O'Reilly)",
        "An Introduction to Statistical Learning by James et al. (Springer)",
        "The Data Science Handbook by Cady (Wiley)",
        "Kaggle Learn Courses",
        "Storytelling with Data by Cole Nussbaumer (Wiley)",
        "Practical Statistics for Data Scientists by Bruce & Bruce (O'Reilly)"
    ],
    "devops": [
        "The DevOps Handbook by Kim et al. (IT Revolution)",
        "Site Reliability Engineering by Google (O'Reilly)",
        "Infrastructure as Code by Kief Morris (O'Reilly)",
        "The Twelve-Factor App Methodology",
        "Continuous Delivery by Humble & Farley (Addison-Wesley)",
        "The Phoenix Project by Kim et al. (IT Revolution)"
    ],
    "legal": [
        "Drafting Contracts by Tina Stark (Aspen Publishers)",
        "Legal Writing in Plain English by Bryan Garner (University of Chicago Press)",
        "Restatement (Second) of Contracts (American Law Institute)",
        "GDPR Official Text and Guidelines (EDPB)",
        "The Bluebook: A Uniform System of Citation",
        "Plain Language for Lawyers by Michele Asprey (Federation Press)"
    ],
    "startup": [
        "Zero to One by Peter Thiel (Crown Business)",
        "The Hard Thing About Hard Things by Ben Horowitz (HarperBusiness)",
        "YC Startup Library (Y Combinator)",
        "Sequoia Capital Pitch Deck Template",
        "The Startup Owner's Manual by Blank & Dorf (K&S Ranch)",
        "Venture Deals by Feld & Mendelson (Wiley)"
    ],
    "architecture": [
        "Designing Data-Intensive Applications by Martin Kleppmann (O'Reilly)",
        "Building Microservices by Sam Newman (O'Reilly)",
        "The Software Architect Elevator by Gregor Hohpe (O'Reilly)",
        "AWS Well-Architected Framework",
        "Patterns of Enterprise Application Architecture by Fowler (Addison-Wesley)",
        "Clean Architecture by Robert C. Martin (Prentice Hall)"
    ],
    "general": [
        "The Art of Prompt Engineering (Community Resources)",
        "OpenAI Best Practices for Prompt Engineering",
        "Anthropic's Constitutional AI Research Papers",
        "Google's Prompt Engineering Guide (Google Cloud)",
        "Learn Prompting (learnprompting.org)",
        "Prompt Engineering for Generative AI by James Phoenix & Mike Taylor (O'Reilly)"
    ]
}

AMBIGUITY_MARKERS = [
    "something", "anything", "whatever", "etc.", "and so on", "maybe",
    "probably", "kind of", "sort of", "somehow", "a few", "a lot",
    "good", "bad", "nice", "interesting", "stuff", "things", "various",
    "several", "many", "few", "better", "worse", "improve", "help",
    "make", "do", "get", "put", "set", "take", "give", "fix",
    "work on", "deal with", "handle", "manage", "look into"
]


# ═══════════════════════════════════════════════════════════════
# MODEL MANAGER
# ═══════════════════════════════════════════════════════════════

class ModelManager:
    """Thread-safe singleton for managing NLP model instances with lazy loading.

    Implements graceful degradation: if a model fails to load or is unavailable,
    the pipeline falls back to regex/heuristic methods without crashing.
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._spacy_nlp = None
        self._transformer_classifier = None
        self._sentence_transformer = None
        self._nltk_ready = False
        self._initialized = True

    def get_spacy(self) -> Optional[Any]:
        if self._spacy_nlp is None and SPACY_AVAILABLE:
            try:
                model_name = os.getenv("SPACY_MODEL", "en_core_web_sm")
                logger.info(f"Loading spaCy model: {model_name}")
                self._spacy_nlp = spacy.load(model_name)
            except OSError as e:
                logger.warning(f"spaCy model not available: {e}. Using fallback heuristics.")
        return self._spacy_nlp

    def get_transformer_classifier(self) -> Optional[Any]:
        if self._transformer_classifier is None and TRANSFORMERS_AVAILABLE:
            try:
                model_name = os.getenv("INTENT_MODEL", "facebook/bart-large-mnli")
                logger.info(f"Loading zero-shot classifier: {model_name}")
                self._transformer_classifier = hf_pipeline(
                    "zero-shot-classification",
                    model=model_name,
                    device=-1
                )
            except Exception as e:
                logger.warning(f"Transformer classifier load failed: {e}. Using fallback heuristics.")
        return self._transformer_classifier

    def get_sentence_transformer(self) -> Optional[Any]:
        if self._sentence_transformer is None and SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                model_name = os.getenv("SENTENCE_MODEL", "all-MiniLM-L6-v2")
                logger.info(f"Loading sentence transformer: {model_name}")
                self._sentence_transformer = SentenceTransformer(model_name)
            except Exception as e:
                logger.warning(f"Sentence transformer load failed: {e}. Using fallback heuristics.")
        return self._sentence_transformer

    def ensure_nltk(self):
        if not self._nltk_ready and NLTK_AVAILABLE:
            try:
                nltk.data.find("tokenizers/punkt")
            except LookupError:
                nltk.download("punkt", quiet=True)
            try:
                nltk.data.find("corpora/stopwords")
            except LookupError:
                nltk.download("stopwords", quiet=True)
            self._nltk_ready = True


# ═══════════════════════════════════════════════════════════════
# DATA CLASSES
# ═══════════════════════════════════════════════════════════════

@dataclass
class PromptAnalysis:
    raw_prompt: str
    word_count: int
    sentence_count: int
    char_count: int
    complexity_score: float
    ambiguity_score: float
    completeness_score: float
    domain: str
    intent: str
    keywords: List[str] = field(default_factory=list)
    entities: List[Dict[str, Any]] = field(default_factory=list)
    missing_info: List[str] = field(default_factory=list)
    ambiguity_markers: List[str] = field(default_factory=list)
    language_style: str = "neutral"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EnhancedPrompt:
    original_prompt: str
    enhanced_prompt: str
    role: str
    requirements: List[str]
    constraints: List[str]
    output_format: str
    references: List[str]
    thought_process: List[Dict[str, str]]
    quality_score: float
    readability_score: float
    confidence_score: float
    domain: str
    intent: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f">>> Enhanced Prompt:\n",
            f"{self.enhanced_prompt}\n",
            f"## REQUIREMENTS ##",
        ]
        for req in self.requirements:
            lines.append(f"- {req}")
        lines.append("\n## CONSTRAINTS ##")
        for con in self.constraints:
            lines.append(f"- {con}")
        lines.append(f"\n## OUTPUT FORMAT ##\n{self.output_format}")
        lines.append("\n## REFERENCE SUGGESTIONS ##")
        for ref in self.references:
            lines.append(f"- {ref}")
        lines.append("\n## THOUGHT PROCESS ##")
        for i, task in enumerate(self.thought_process, 1):
            lines.append(f"*Subtask {i}*")
            lines.append(f"- Description: {task.get('description', '')}")
            lines.append(f"- Reasoning: {task.get('reasoning', '')}")
            lines.append(f"- Success Criteria: {task.get('success_criteria', '')}")
        lines.append(f"\n---")
        lines.append(
            f"**Quality Score:** {self.quality_score:.1f}/100 | "
            f"**Readability:** {self.readability_score:.1f}/100 | "
            f"**Confidence:** {self.confidence_score:.1f}/100"
        )
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# PROMPT ANALYZER
# ═══════════════════════════════════════════════════════════════

class PromptAnalyzer:
    """NLP-based prompt analysis with multiple fallback strategies.

    Uses spaCy, transformers, sklearn, regex, and heuristic methods
    in a cascading fallback architecture to maximize robustness.
    """

    def __init__(self):
        self.manager = ModelManager()
        self.manager.ensure_nltk()
        self.stopwords = set()
        if NLTK_AVAILABLE:
            try:
                self.stopwords = set(stopwords.words("english"))
            except Exception:
                pass
        if not self.stopwords:
            self.stopwords = {
                "the", "a", "an", "is", "are", "was", "were", "be", "been",
                "being", "have", "has", "had", "do", "does", "did", "will",
                "would", "could", "should", "may", "might", "must", "shall",
                "can", "need", "ought", "used", "to", "of", "in", "for",
                "on", "with", "at", "by", "from", "as", "into", "through",
                "during", "before", "after", "above", "below", "between",
                "under", "again", "further", "then", "once", "here", "there",
                "when", "where", "why", "how", "all", "each", "few", "more",
                "most", "other", "some", "such", "no", "nor", "not", "only",
                "own", "same", "so", "than", "too", "very", "just", "and",
                "but", "if", "or", "because", "until", "while", "this",
                "that", "these", "those", "i", "me", "my", "myself", "we",
                "our", "ours", "ourselves", "you", "your", "yours", "yourself"
            }

    def analyze(self, prompt: str) -> PromptAnalysis:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        text = prompt.strip()
        words = self._tokenize_words(text)
        sentences = self._tokenize_sentences(text)

        word_count = len(words)
        sentence_count = len(sentences)
        char_count = len(text)

        domain = self._detect_domain(text, words)
        intent = self._detect_intent(text, domain)
        keywords = self._extract_keywords(text, words, top_n=12)
        entities = self._extract_entities(text)
        ambiguity_markers, ambiguity_score = self._detect_ambiguity(text, words)
        missing_info = self._detect_missing_info(text)
        complexity = self._calculate_complexity(text, word_count, sentence_count, keywords)
        completeness = self._calculate_completeness(missing_info, ambiguity_score)
        style = self._detect_language_style(text)

        return PromptAnalysis(
            raw_prompt=text,
            word_count=word_count,
            sentence_count=sentence_count,
            char_count=char_count,
            complexity_score=complexity,
            ambiguity_score=ambiguity_score,
            completeness_score=completeness,
            domain=domain,
            intent=intent,
            keywords=keywords,
            entities=entities,
            missing_info=missing_info,
            ambiguity_markers=ambiguity_markers,
            language_style=style
        )

    def _tokenize_words(self, text: str) -> List[str]:
        text = text.lower()
        return re.findall(r"\b[a-zA-Z]+\b", text)

    def _tokenize_sentences(self, text: str) -> List[str]:
        if NLTK_AVAILABLE:
            try:
                return sent_tokenize(text)
            except Exception:
                pass
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _detect_domain(self, text: str, words: List[str]) -> str:
        text_lower = text.lower()
        scores = {}

        # Keyword scoring with multi-word boost
        for domain, keywords in DOMAIN_KEYWORDS.items():
            score = 0
            for kw in keywords:
                if kw in text_lower:
                    score += 1
                if " " in kw and kw in text_lower:
                    score += 2
            scores[domain] = score

        # spaCy semantic similarity
        nlp = self.manager.get_spacy()
        if nlp is not None:
            try:
                doc = nlp(text)
                for domain, keywords in DOMAIN_KEYWORDS.items():
                    domain_docs = [nlp(kw) for kw in keywords[:5] if nlp(kw).has_vector]
                    if domain_docs:
                        sim_scores = [doc.similarity(d) for d in domain_docs]
                        scores[domain] = scores.get(domain, 0) + (sum(sim_scores) / len(sim_scores)) * 10
            except Exception as e:
                logger.debug(f"spaCy domain similarity failed: {e}")

        # TF-IDF fallback
        if not scores or max(scores.values()) < 2:
            try:
                vectorizer = TfidfVectorizer(stop_words="english", max_features=100)
                domain_texts = [" ".join(kws) for kws in DOMAIN_KEYWORDS.values()]
                all_texts = [text_lower] + domain_texts
                tfidf = vectorizer.fit_transform(all_texts)
                similarities = cosine_similarity(tfidf[0:1], tfidf[1:]).flatten()
                for i, domain in enumerate(DOMAIN_KEYWORDS.keys()):
                    scores[domain] = scores.get(domain, 0) + similarities[i] * 8
            except Exception as e:
                logger.debug(f"TF-IDF domain detection failed: {e}")

        if not scores or max(scores.values()) == 0:
            return "general"

        best_domain = max(scores, key=scores.get)
        return best_domain if scores[best_domain] >= 1 else "general"

    def _detect_intent(self, text: str, domain: str) -> str:
        text_lower = text.lower()

        # Transformer zero-shot classification
        classifier = self.manager.get_transformer_classifier()
        if classifier is not None:
            try:
                result = classifier(text, candidate_labels=INTENT_CATEGORIES, multi_label=False)
                if result and "labels" in result and result["labels"]:
                    return result["labels"][0]
            except Exception as e:
                logger.debug(f"Transformer intent detection failed: {e}")

        # Heuristic intent detection
        intent_signals = {
            "creative_writing": [
                "write a story", "create a character", "draft", "narrative", "poem",
                "fiction", "creative", "novel", "screenplay", "dialogue", "plot"
            ],
            "technical_coding": [
                "write code", "function", "algorithm", "debug", "implement",
                "refactor", "script", "program", "api", "class", "module",
                "optimize code", "fix bug", "build app"
            ],
            "analytical_research": [
                "research", "analyze", "study", "investigate", "evaluate",
                "compare", "synthesize", "literature", "hypothesis", "methodology"
            ],
            "business_strategy": [
                "strategy", "business plan", "market analysis", "competitive",
                "revenue model", "go-to-market", "kpi", "roi", "stakeholder"
            ],
            "instructional_howto": [
                "how to", "step by step", "guide", "tutorial", "instructions",
                "walkthrough", "process", "procedure", "recipe", "manual"
            ],
            "explanatory_learning": [
                "explain", "what is", "how does", "why is", "concept",
                "definition", "meaning", "principles", "theory", "overview"
            ],
            "problem_solving": [
                "solve", "fix", "troubleshoot", "issue", "problem", "error",
                "solution", "optimize", "resolve", "debug", "repair"
            ],
            "data_analysis": [
                "analyze data", "dataset", "visualization", "correlation",
                "trend", "metrics", "kpi", "statistics", "dashboard", "report"
            ],
            "marketing_content": [
                "campaign", "landing page", "email", "ad copy", "seo",
                "content strategy", "brand voice", "conversion", "funnel"
            ],
            "cybersecurity_audit": [
                "audit", "vulnerability", "penetration test", "security assessment",
                "compliance check", "threat model", "risk assessment"
            ],
            "legal_drafting": [
                "draft contract", "legal document", "terms", "policy",
                "compliance", "regulation", "clause", "agreement"
            ],
            "devops_automation": [
                "automate", "pipeline", "deployment", "infrastructure",
                "ci/cd", "monitoring", "terraform", "kubernetes"
            ],
            "startup_planning": [
                "business model", "pitch deck", "mvp", "fundraising",
                "investor", "traction", "burn rate", "runway", "pmf"
            ],
            "system_architecture": [
                "system design", "architecture", "microservices", "scalability",
                "database design", "api design", "event-driven", "latency"
            ],
            "general_conversation": [
                "chat", "talk", "discuss", "conversation", "opinion",
                "thoughts", "hello", "hi", "hey", "what do you think"
            ]
        }

        scores = {}
        for intent, signals in intent_signals.items():
            score = 0
            for sig in signals:
                if sig in text_lower:
                    score += 2
                sig_words = sig.split()
                if len(sig_words) > 1 and all(w in text_lower for w in sig_words):
                    score += 1
            scores[intent] = score

        # Domain-intent alignment boost
        domain_intent_map = {
            "coding": "technical_coding",
            "writing": "creative_writing",
            "business": "business_strategy",
            "research": "analytical_research",
            "marketing": "marketing_content",
            "cybersecurity": "cybersecurity_audit",
            "ai_ml": "analytical_research",
            "education": "explanatory_learning",
            "storytelling": "creative_writing",
            "data_science": "data_analysis",
            "devops": "devops_automation",
            "legal": "legal_drafting",
            "startup": "startup_planning",
            "architecture": "system_architecture"
        }
        if domain in domain_intent_map:
            scores[domain_intent_map[domain]] = scores.get(domain_intent_map[domain], 0) + 3

        if not scores or max(scores.values()) == 0:
            return "general_conversation"

        return max(scores, key=scores.get)

    def _extract_keywords(self, text: str, words: List[str], top_n: int = 12) -> List[str]:
        filtered = [w for w in words if w not in self.stopwords and len(w) > 2]
        if not filtered:
            return []

        freq = Counter(filtered)
        top_freq = [word for word, count in freq.most_common(top_n)]

        try:
            vectorizer = TfidfVectorizer(
                max_features=60, stop_words="english", ngram_range=(1, 2)
            )
            docs = [text, " ".join(filtered)]
            tfidf = vectorizer.fit_transform(docs)
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf[0].toarray().flatten()
            top_indices = scores.argsort()[-top_n:][::-1]
            top_tfidf = [feature_names[i] for i in top_indices if scores[i] > 0]
            combined = list(dict.fromkeys(top_tfidf + top_freq))
            return combined[:top_n]
        except Exception:
            return top_freq[:top_n]

    def _extract_entities(self, text: str) -> List[Dict[str, Any]]:
        entities = []
        nlp = self.manager.get_spacy()
        if nlp is not None:
            try:
                doc = nlp(text)
                for ent in doc.ents:
                    entities.append({
                        "text": ent.text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char
                    })
            except Exception as e:
                logger.debug(f"spaCy NER failed: {e}")

        # Regex fallback entities
        emails = re.findall(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text
        )
        for email in emails:
            if not any(e["text"] == email for e in entities):
                idx = text.find(email)
                entities.append({
                    "text": email, "label": "EMAIL",
                    "start": idx, "end": idx + len(email)
                })

        urls = re.findall(r'https?://\S+|www\.\S+', text)
        for url in urls:
            if not any(e["text"] == url for e in entities):
                idx = text.find(url)
                entities.append({
                    "text": url, "label": "URL",
                    "start": idx, "end": idx + len(url)
                })

        numbers = re.findall(
            r'\b\d+\.?\d*\s*(?:GB|MB|TB|ms|s|kg|km|USD|\$|€|£|%|px|em|rem|dpi|ppi|fps|rpm|mph|kmh)?\b',
            text, re.IGNORECASE
        )
        for num in numbers:
            if not any(e["text"] == num for e in entities):
                idx = text.find(num)
                entities.append({
                    "text": num, "label": "QUANTITY",
                    "start": idx, "end": idx + len(num)
                })

        return entities

    def _detect_ambiguity(self, text: str, words: List[str]) -> Tuple[List[str], float]:
        text_lower = text.lower()
        found = []
        for marker in AMBIGUITY_MARKERS:
            if marker in text_lower:
                found.append(marker)

        vague_patterns = [
            r'\b(good|bad|better|best|nice|great|awesome|terrible|awful)\b',
            r'\b(something|anything|everything|nothing)\b',
            r'\b(stuff|things|items|objects)\b',
            r'\b(etc\.?|and so on|and more|and others)\b',
            r'\b(help me with|assist with|work on|deal with|look into)\b',
        ]
        for pattern in vague_patterns:
            matches = re.findall(pattern, text_lower)
            found.extend(matches)

        found = list(set(found))

        if not words:
            return found, 0.0

        density = len(found) / len(words) * 100
        severity = sum(
            3 if m in ["something", "anything", "stuff", "things", "etc.", "and so on"]
            else 1 for m in found
        )
        score = min(100, density * 2 + severity * 5)
        return found, score

    def _detect_missing_info(self, text: str) -> List[str]:
        missing = []
        text_lower = text.lower()

        checks = {
            "format_specification": (
                r"\b(format|structure|layout|template|style|markdown|json|xml|yaml|csv|table|bullet|numbered)\b",
                "Output format not specified"
            ),
            "audience_definition": (
                r"\b(audience|reader|user|stakeholder|client|customer|team|developer|manager|executive|beginner|expert)\b",
                "Target audience not defined"
            ),
            "length_guidance": (
                r"\b(length|word count|pages|paragraphs|sections|duration|words|characters|lines|depth|brief|detailed)\b",
                "Length or scope not specified"
            ),
            "examples_provided": (
                r"\b(example|sample|instance|demonstration|illustration|such as|like|e\.g\.|i\.e\.)\b",
                "No examples or references provided"
            ),
            "constraints_defined": (
                r"\b(constraint|limitation|restriction|boundary|rule|must not|avoid|exclude|don\'t|never|prohibit|limit)\b",
                "Constraints or boundaries not defined"
            ),
            "context_background": (
                r"\b(context|background|situation|scenario|environment|domain|industry|company|project|use case)\b",
                "Context or background missing"
            ),
            "output_deliverable": (
                r"\b(output|deliverable|result|outcome|artifact|file|document|report|summary|analysis|code|text)\b",
                "Expected output or deliverable unclear"
            ),
            "success_criteria": (
                r"\b(success|criteria|metric|kpi|goal|objective|target|standard|quality|measure|benchmark)\b",
                "Success criteria not defined"
            ),
            "tone_voice": (
                r"\b(tone|voice|style|persona|manner|approach|attitude|professional|casual|formal|technical|friendly|authoritative)\b",
                "Tone or voice not specified"
            ),
        }

        for key, (pattern, message) in checks.items():
            if not re.search(pattern, text_lower):
                missing.append(message)

        return missing

    def _calculate_complexity(self, text: str, word_count: int, sentence_count: int, keywords: List[str]) -> float:
        if sentence_count == 0:
            return 0.0

        avg_sentence_length = word_count / sentence_count
        unique_words = len(set(w.lower() for w in re.findall(r"\b[a-zA-Z]+\b", text)))
        ttr = unique_words / word_count if word_count > 0 else 0
        tech_markers = len(keywords)
        questions = len(re.findall(r'\?', text))
        conditionals = len(re.findall(r'\b(if|when|unless|provided that|assuming|given that)\b', text.lower()))
        lists = len(re.findall(r'\n\s*[-*•]\s+', text))

        length_score = min(30, avg_sentence_length * 2)
        diversity_score = min(25, ttr * 100)
        tech_score = min(25, tech_markers * 2.5)
        structure_score = min(20, (questions + conditionals + lists) * 3)

        return length_score + diversity_score + tech_score + structure_score

    def _calculate_completeness(self, missing_info: List[str], ambiguity_score: float) -> float:
        missing_penalty = len(missing_info) * 8
        ambiguity_penalty = ambiguity_score * 0.5
        score = 100 - missing_penalty - ambiguity_penalty
        return max(0, min(100, score))

    def _detect_language_style(self, text: str) -> str:
        text_lower = text.lower()
        formal_markers = len(re.findall(
            r'\b(please|kindly|would|could|shall|may i|i would like|request|formally|regarding|concerning|hereby|therefore|furthermore|moreover|pursuant|notwithstanding)\b',
            text_lower
        ))
        casual_markers = len(re.findall(
            r'\b(hey|hi|hello|thanks|cool|awesome|btw|lol|omg|gonna|wanna|kinda|sorta|yeah|nope|dunno|yep|nah)\b',
            text_lower
        ))
        technical_markers = len(re.findall(
            r'\b(implementation|configuration|parameter|optimization|algorithm|framework|architecture|protocol|interface|api|endpoint|deployment|infrastructure|schema)\b',
            text_lower
        ))

        if technical_markers > formal_markers and technical_markers > casual_markers:
            return "technical"
        elif formal_markers > casual_markers:
            return "formal"
        elif casual_markers > formal_markers:
            return "casual"
        return "neutral"


# ═══════════════════════════════════════════════════════════════
# PROMPT ENHANCER
# ═══════════════════════════════════════════════════════════════

class PromptEnhancer:
    """Core prompt enhancement engine.

    Transforms raw prompts into professionally structured, context-aware,
    constraint-rich prompts optimized for advanced LLM performance.
    """

    def __init__(self):
        self.analyzer = PromptAnalyzer()
        self.reference_generator = ReferenceGenerator()
        self.thought_generator = ThoughtProcessGenerator()
        self.quality_evaluator = QualityEvaluator()

    def enhance(self, prompt: str, analysis: Optional[PromptAnalysis] = None) -> EnhancedPrompt:
        if analysis is None:
            analysis = self.analyzer.analyze(prompt)

        role = DOMAIN_ROLES.get(analysis.domain, DOMAIN_ROLES["general"])
        enhanced_body = self._build_enhanced_body(prompt, analysis, role)
        requirements = self._generate_requirements(analysis)
        constraints = self._generate_constraints(analysis)
        output_format = self._generate_output_format(analysis)
        references = self.reference_generator.generate(analysis.domain, analysis.intent)
        thought_process = self.thought_generator.generate(analysis.domain, analysis.intent, prompt)
        quality = self.quality_evaluator.evaluate(enhanced_body, requirements, constraints, output_format)

        return EnhancedPrompt(
            original_prompt=prompt,
            enhanced_prompt=enhanced_body,
            role=role,
            requirements=requirements,
            constraints=constraints,
            output_format=output_format,
            references=references,
            thought_process=thought_process,
            quality_score=quality["overall_score"],
            readability_score=quality["readability_score"],
            confidence_score=quality["confidence_score"],
            domain=analysis.domain,
            intent=analysis.intent
        )

    def _build_enhanced_body(self, prompt: str, analysis: PromptAnalysis, role: str) -> str:
        parts = []
        parts.append(self._generate_introduction(analysis, role))

        context = self._generate_context_expansion(analysis)
        if context:
            parts.append(context)

        task_breakdown = self._generate_task_breakdown(prompt, analysis)
        parts.append(task_breakdown)

        reasoning = self._generate_reasoning_framework(analysis)
        if reasoning:
            parts.append(reasoning)

        parts.append(
            f"\nOperate as a {role}. Apply domain-specific best practices, "
            f"industry standards, and proven methodologies relevant to "
            f"{analysis.domain.replace('_', ' ')}."
        )

        parts.append(self._generate_closing_instruction(analysis))
        return "\n\n".join(parts)

    def _generate_introduction(self, analysis: PromptAnalysis, role: str) -> str:
        intros = {
            "technical_coding": (
                f"You are a {role}. Your objective is to deliver production-quality, "
                f"well-documented, and optimized code solutions. The following request "
                f"requires expert-level software engineering practices including error handling, "
                f"testing considerations, and performance awareness."
            ),
            "creative_writing": (
                f"As a {role}, craft compelling, original, and emotionally resonant content. "
                f"The following creative brief demands narrative excellence, stylistic precision, "
                f"and audience-aware composition."
            ),
            "analytical_research": (
                f"Functioning as a {role}, conduct rigorous, evidence-based analysis. "
                f"The research inquiry below requires methodological soundness, critical evaluation, "
                f"scholarly depth, and transparent acknowledgment of limitations."
            ),
            "business_strategy": (
                f"In your capacity as a {role}, develop actionable, data-informed strategic recommendations. "
                f"The business challenge presented requires market acumen, operational insight, "
                f"and risk-aware decision framing."
            ),
            "instructional_howto": (
                f"As a {role}, produce clear, sequential, and foolproof instructions. "
                f"The procedural request below must be accessible to the intended audience "
                f"while maintaining technical accuracy and completeness."
            ),
            "explanatory_learning": (
                f"Acting as a {role}, provide a comprehensive, layered explanation. "
                f"The conceptual query requires pedagogical clarity, appropriate analogies, "
                f"progressive complexity, and formative assessment checkpoints."
            ),
            "problem_solving": (
                f"As a {role}, diagnose root causes and formulate robust solutions. "
                f"The problem statement demands systematic troubleshooting, validated remediation, "
                f"and preventive measures."
            ),
            "data_analysis": (
                f"In your role as a {role}, perform rigorous statistical and analytical work. "
                f"The dataset and questions require methodological precision, insightful interpretation, "
                f"and reproducible documentation."
            ),
            "marketing_content": (
                f"As a {role}, create high-conversion, brand-aligned content. "
                f"The marketing objective requires audience psychology, channel optimization, "
                f"and measurable impact design."
            ),
            "cybersecurity_audit": (
                f"Operating as a {role}, assess security posture with adversarial rigor. "
                f"The audit scope requires threat modeling, vulnerability analysis, "
                f"compliance alignment, and prioritized remediation."
            ),
            "legal_drafting": (
                f"As a {role}, draft precise, enforceable, and compliant legal text. "
                f"The document requires jurisdictional awareness, risk mitigation, "
                f"plain-language clarity, and attorney-review readiness."
            ),
            "devops_automation": (
                f"In your capacity as a {role}, design resilient, scalable automation. "
                f"The infrastructure requirement demands reliability engineering, "
                f"observability, and operational excellence."
            ),
            "startup_planning": (
                f"As a {role}, validate assumptions and build defensible strategy. "
                f"The venture concept requires market validation, financial modeling, "
                f"execution planning, and investor-grade presentation."
            ),
            "system_architecture": (
                f"Acting as a {role}, design elegant, scalable, and maintainable systems. "
                f"The architectural challenge requires trade-off analysis, pattern application, "
                f"future-proofing, and decision rationale documentation."
            ),
            "general_conversation": (
                f"As a {role}, engage thoughtfully and comprehensively. "
                f"The following topic requires balanced perspective, factual accuracy, "
                f"clear communication, and intellectual humility."
            )
        }

        base_intro = intros.get(analysis.intent, intros["general_conversation"])

        if analysis.missing_info:
            base_intro += (
                f"\n\nNote: The original request lacks explicit guidance on "
                f"{', '.join(analysis.missing_info[:3])}. "
                f"Please infer best-practice defaults while highlighting assumptions."
            )

        if analysis.ambiguity_markers:
            base_intro += (
                f"\n\nClarification: The original prompt contains ambiguous terms "
                f"({', '.join(analysis.ambiguity_markers[:5])}). "
                f"Interpret these using domain-standard definitions unless context suggests otherwise."
            )

        return base_intro

    def _generate_context_expansion(self, analysis: PromptAnalysis) -> Optional[str]:
        if not analysis.missing_info:
            return None

        expansions = []
        for missing in analysis.missing_info:
            if "format" in missing.lower():
                expansions.append(
                    "Assume a structured, professional output format unless the domain strongly "
                    "suggests otherwise (e.g., code blocks for programming, markdown sections for documentation)."
                )
            elif "audience" in missing.lower():
                expansions.append(
                    "Tailor language complexity and depth to an intermediate-to-advanced practitioner in this domain."
                )
            elif "length" in missing.lower():
                expansions.append(
                    "Provide comprehensive coverage appropriate to the complexity of the topic; "
                    "include executive summaries for lengthy outputs."
                )
            elif "example" in missing.lower():
                expansions.append(
                    "Include concrete, realistic examples to illustrate abstract concepts or demonstrate practical application."
                )
            elif "constraint" in missing.lower():
                expansions.append(
                    "Apply standard professional constraints: accuracy, originality, ethical compliance, "
                    "and relevance to the stated objective."
                )
            elif "context" in missing.lower():
                expansions.append(
                    "Assume a general professional context unless domain signals indicate a specialized environment "
                    "(startup, enterprise, academic, government, etc.)."
                )
            elif "success" in missing.lower():
                expansions.append(
                    "Define implicit success criteria based on domain standards: correctness, completeness, "
                    "usability, and strategic alignment."
                )
            elif "tone" in missing.lower():
                expansions.append(
                    "Adopt a professional, authoritative yet accessible tone suitable for expert consultation."
                )

        if expansions:
            return "## CONTEXT EXPANSION ##\n" + "\n".join(f"- {exp}" for exp in set(expansions))
        return None

    def _generate_task_breakdown(self, prompt: str, analysis: PromptAnalysis) -> str:
        lines = ["## TASK BREAKDOWN ##"]
        sentences = analysis.raw_prompt.replace('?', '.').split('.')
        tasks = [s.strip() for s in sentences if len(s.strip()) > 10]

        if len(tasks) <= 1:
            lines.append(f"1. **Primary Objective:** {prompt.strip()}")
            lines.append("   - Analyze requirements and constraints thoroughly.")
            lines.append("   - Develop a comprehensive response addressing all aspects.")
            lines.append("   - Validate output against domain best practices and quality standards.")
        else:
            for i, task in enumerate(tasks, 1):
                lines.append(f"{i}. **Task {i}:** {task}")
                lines.append("   - Approach with domain-appropriate methodology.")
                lines.append("   - Ensure coherence with overall objective and other tasks.")

        lines.append("\n**Cross-Cutting Concerns:**")
        lines.append("- Maintain factual accuracy and cite sources where applicable.")
        lines.append("- Ensure logical flow and progressive disclosure of information.")
        lines.append("- Validate assumptions explicitly and note any inferred requirements.")
        return "\n".join(lines)

    def _generate_reasoning_framework(self, analysis: PromptAnalysis) -> Optional[str]:
        frameworks = {
            "technical_coding": (
                "Apply Test-Driven Development thinking: clarify requirements → design interface → "
                "implement core logic → handle edge cases → optimize → document → review for security."
            ),
            "analytical_research": (
                "Use the scientific method: define question → review literature → formulate hypothesis → "
                "design methodology → analyze evidence → synthesize findings → acknowledge limitations → propose future work."
            ),
            "business_strategy": (
                "Apply McKinsey-style structured thinking: define problem → break into MECE components → "
                "analyze each with data → synthesize insights → recommend actions → outline risks → define next steps."
            ),
            "problem_solving": (
                "Use first-principles reasoning: deconstruct to fundamentals → identify root cause → "
                "generate multiple solutions → evaluate trade-offs (cost, time, risk) → recommend optimal path → define validation."
            ),
            "data_analysis": (
                "Follow CRISP-DM methodology: business understanding → data understanding → preparation → "
                "modeling → evaluation → deployment insights → monitoring plan."
            ),
            "system_architecture": (
                "Apply ADR (Architecture Decision Record) thinking: context → problem → constraints → "
                "options analysis → decision → consequences → validation → migration path."
            ),
            "creative_writing": (
                "Use narrative engineering: premise → character arcs → conflict design → scene sequencing → "
                "theme integration → revision for impact → polish for voice consistency."
            ),
            "marketing_content": (
                "Apply AIDA or PAS framework: capture Attention → build Interest → create Desire → prompt Action. "
                "Or: Identify Problem → Agitate pain → present Solution → provide Proof → call to Action."
            ),
            "cybersecurity_audit": (
                "Follow NIST framework: identify assets → protect with controls → detect anomalies → "
                "respond to incidents → recover operations. Map findings to risk registers and compliance controls."
            ),
            "legal_drafting": (
                "Apply IRAC method: Identify Issue → state applicable Rule → Apply to facts → reach Conclusion. "
                "Ensure plain language summaries and enforceability review."
            ),
            "startup_planning": (
                "Use Lean Canvas logic: problem → solution → key metrics → unique value proposition → "
                "unfair advantage → channels → customer segments → cost structure → revenue streams → validation plan."
            ),
            "devops_automation": (
                "Apply GitOps principles: declarative configuration → versioned and immutable → pulled automatically → "
                "continuously reconciled → observable and auditable → rollback-capable."
            )
        }

        framework = frameworks.get(analysis.intent)
        if framework:
            return f"## REASONING FRAMEWORK ##\n{framework}"
        return None

    def _generate_requirements(self, analysis: PromptAnalysis) -> List[str]:
        reqs = [
            f"Domain expertise: Respond with {analysis.domain.replace('_', ' ')}-specific depth and accuracy.",
            "Completeness: Address all implicit and explicit aspects of the request.",
            "Accuracy: Verify facts, calculations, and technical details. Flag uncertainties explicitly.",
            "Clarity: Use precise terminology. Define jargon on first use unless targeting expert audiences.",
            "Structure: Organize content logically with clear headings, progression, and navigability."
        ]

        domain_reqs = {
            "coding": [
                "Include error handling and edge case considerations for all functions.",
                "Provide code comments explaining non-obvious logic and design decisions.",
                "Follow language-specific style guides and naming conventions.",
                "Consider performance implications and Big-O complexity where relevant.",
                "Address security vectors (injection, XSS, auth, secrets management)."
            ],
            "writing": [
                "Maintain consistent voice and tone throughout the piece.",
                "Use active voice and concrete nouns where possible.",
                "Vary sentence structure for rhythm, engagement, and readability.",
                "Ensure grammatical correctness, polished prose, and appropriate register."
            ],
            "business": [
                "Ground recommendations in data, market realities, and comparable analysis.",
                "Identify risks, dependencies, and mitigation strategies explicitly.",
                "Include actionable next steps with ownership, timeline, and resource estimates.",
                "Align suggestions with stakeholder value and organizational strategic goals."
            ],
            "research": [
                "Distinguish between established facts, emerging findings, and speculation.",
                "Cite authoritative sources and methodologies with proper attribution.",
                "Acknowledge limitations, scope boundaries, and potential biases.",
                "Use appropriate statistical or analytical rigor for the methodology chosen."
            ],
            "marketing": [
                "Align messaging with target persona pain points, aspirations, and journey stage.",
                "Include clear calls-to-action and conversion pathway design.",
                "Optimize for channel-specific constraints (character limits, SEO, visual context).",
                "Ensure brand voice consistency, legal compliance, and ethical persuasion."
            ],
            "cybersecurity": [
                "Prioritize defense-in-depth, least-privilege, and zero-trust principles.",
                "Map recommendations to relevant frameworks (NIST, ISO 27001, OWASP, CIS).",
                "Include severity ratings, CVSS scores where applicable, and remediation priorities.",
                "Address both technical controls and procedural/governance controls."
            ],
            "ai_ml": [
                "Specify data requirements, preprocessing steps, and feature engineering rationale.",
                "Discuss model selection rationale, validation strategy, and baseline comparison.",
                "Address bias, fairness, explainability, and ethical considerations.",
                "Include reproducibility guidelines (random seeds, environment, package versions)."
            ],
            "education": [
                "Align with explicit or inferred learning objectives and assessment criteria.",
                "Scaffold complexity appropriately for the target developmental level.",
                "Include formative checks and summative evaluation points.",
                "Provide differentiation strategies for diverse learners and accessibility needs."
            ],
            "storytelling": [
                "Develop compelling character motivation, arcs, and relational dynamics.",
                "Maintain narrative tension, appropriate pacing, and scene-level momentum.",
                "Show rather than tell; use sensory details, subtext, and implication.",
                "Ensure thematic coherence, structural integrity, and satisfying resolution."
            ],
            "data_science": [
                "Document data sources, cleaning steps, assumptions, and known limitations.",
                "Include exploratory analysis with visual descriptions and statistical summaries.",
                "Report metrics with confidence intervals, effect sizes, and significance where applicable.",
                "Ensure reproducibility and version control of analysis code and outputs."
            ],
            "devops": [
                "Design for observability, resilience, scalability, and security by default.",
                "Include Infrastructure-as-Code principles and version control practices.",
                "Address secret management, network policies, and compliance hardening.",
                "Provide rollback strategies, disaster recovery considerations, and runbook references."
            ],
            "legal": [
                "Ensure jurisdictional appropriateness and regulatory compliance alignment.",
                "Use precise legal terminology with plain-language summaries for non-lawyers.",
                "Address liability, indemnification, termination, and dispute resolution.",
                "Flag areas requiring licensed attorney review and customization."
            ],
            "startup": [
                "Validate assumptions with market data, comparable analysis, and expert interviews.",
                "Include financial projections with clear assumptions, sensitivity analysis, and unit economics.",
                "Address go-to-market strategy, competitive positioning, and moat defensibility.",
                "Identify key risks, mitigation strategies, and contingency plans for investors."
            ],
            "architecture": [
                "Document trade-offs (CAP, consistency, latency, throughput, cost, complexity).",
                "Include scalability patterns, failure modes, and blast radius containment.",
                "Address data modeling, API design, integration patterns, and migration paths.",
                "Provide diagrams in text-based formats (Mermaid, ASCII, PlantUML) where helpful."
            ]
        }

        if analysis.domain in domain_reqs:
            reqs.extend(domain_reqs[analysis.domain])

        if "Output format not specified" in analysis.missing_info:
            reqs.append("Format output using clear structural markers appropriate to the content type.")
        if "Target audience not defined" in analysis.missing_info:
            reqs.append("Assume an intermediate practitioner audience unless context strongly suggests otherwise.")
        if "Length or scope not specified" in analysis.missing_info:
            reqs.append("Provide sufficient depth for practical application; use summaries for overview sections.")

        return reqs

    def _generate_constraints(self, analysis: PromptAnalysis) -> List[str]:
        constraints = [
            "Do not hallucinate facts, statistics, or source citations.",
            "Do not include harmful, unethical, or illegal content.",
            "Do not assume access to proprietary or non-public information unless explicitly stated.",
            "Maintain professional tone; avoid colloquialisms unless the domain specifically requires them.",
            "Respect intellectual property; do not reproduce copyrighted material verbatim without attribution."
        ]

        domain_constraints = {
            "coding": [
                "Do not use deprecated APIs or libraries without explicit justification and migration path.",
                "Do not ignore security vulnerabilities (SQL injection, XSS, buffer overflow, SSRF, CSRF).",
                "Avoid 'magic numbers', hardcoded values, and unparameterized queries without explanation."
            ],
            "writing": [
                "Avoid clichés, generic platitudes, filler content, and purple prose.",
                "Do not change established facts or historical events in non-fiction contexts.",
                "Maintain originality; do not plagiarize existing works or closely paraphrase without citation."
            ],
            "business": [
                "Do not make unsubstantiated market claims or financial projections without stated assumptions.",
                "Avoid generic advice that ignores organizational context, culture, and resource constraints.",
                "Do not recommend illegal, unethical, or anti-competitive practices."
            ],
            "research": [
                "Do not fabricate study results, p-values, citations, or methodological details.",
                "Avoid overgeneralizing from limited, biased, or non-representative samples.",
                "Do not ignore contradictory evidence or alternative explanations."
            ],
            "marketing": [
                "Do not make false, misleading, or unsubstantiated claims about products or services.",
                "Avoid manipulative dark patterns, deceptive design, or predatory targeting.",
                "Ensure compliance with GDPR, CAN-SPAM, CCPA, and platform advertising policies."
            ],
            "cybersecurity": [
                "Do not provide instructions for illegal hacking, unauthorized access, or malware creation.",
                "Avoid recommending security theater over substantive, measurable controls.",
                "Do not dismiss zero-day risks, supply chain threats, or social engineering vectors."
            ],
            "ai_ml": [
                "Do not claim capabilities, accuracy, or safety beyond the model's or method's proven limits.",
                "Avoid ignoring dataset bias, fairness implications, or environmental impact.",
                "Do not recommend unvalidated production deployment or lack of monitoring."
            ],
            "legal": [
                "Do not provide advice that substitutes for licensed legal counsel in the relevant jurisdiction.",
                "Avoid ambiguous language in enforceable clauses or operative provisions.",
                "Do not ignore mandatory statutory requirements or regulatory filing obligations."
            ],
            "startup": [
                "Do not guarantee funding, valuation, or success outcomes.",
                "Avoid ignoring regulatory requirements (securities, labor, tax, data privacy).",
                "Do not recommend unsustainable growth hacking over genuine product-market fit."
            ],
            "architecture": [
                "Do not propose architectures that ignore stated scalability, latency, or availability requirements.",
                "Avoid over-engineering simple problems or under-engineering complex, critical systems.",
                "Do not ignore operational costs, maintenance burden, or team skill constraints."
            ]
        }

        if analysis.domain in domain_constraints:
            constraints.extend(domain_constraints[analysis.domain])

        if analysis.ambiguity_score > 30:
            constraints.append(
                "Where the original request is ambiguous, state your interpretation explicitly "
                "and provide alternatives if multiple valid readings exist."
            )

        return constraints

    def _generate_output_format(self, analysis: PromptAnalysis) -> str:
        formats = {
            "coding": (
                "Provide code in fenced code blocks with language identifier. "
                "Include explanation before and after blocks. Use markdown headers for sections: "
                "Overview, Implementation, Usage Example, Edge Cases, Complexity Analysis, Security Notes."
            ),
            "writing": (
                "Use markdown formatting. Include title, introduction, body sections with subheadings, "
                "and conclusion. For creative works, include character notes or style guide references in appendices."
            ),
            "business": (
                "Structure as executive summary followed by detailed analysis. Use bullet points for recommendations, "
                "tables for comparative data, and numbered lists for action items with owners and timelines."
            ),
            "research": (
                "Follow academic structure: Abstract, Introduction, Literature Review, Methodology, Analysis, "
                "Discussion, Conclusion, References. Use APA-style in-text citations where applicable."
            ),
            "marketing": (
                "Include headline options, body copy variants, CTA options, and channel-specific adaptations. "
                "Use tables for A/B test variants and performance projections."
            ),
            "cybersecurity": (
                "Use risk register format: ID, Finding, Severity, Evidence, Recommendation, Remediation Priority, "
                "CVSS score where applicable. Include executive summary and technical appendix."
            ),
            "ai_ml": (
                "Structure as: Problem Statement, Data Requirements, Methodology, Model Selection, Training Protocol, "
                "Evaluation Metrics, Deployment Strategy, Ethical Considerations, Reproducibility Checklist."
            ),
            "education": (
                "Use lesson plan or curriculum format: Learning Objectives, Prerequisites, Materials, Procedure, "
                "Assessment, Differentiation, Standards Alignment, Extension Activities."
            ),
            "storytelling": (
                "Provide narrative text with optional chapter/scene breakdowns. Include character sketches, "
                "setting descriptions, and thematic notes in appendices or metadata blocks."
            ),
            "data_science": (
                "Structure as: Executive Summary, Data Overview, Methodology, Key Findings (with visual descriptions), "
                "Statistical Validation, Recommendations, Appendix (code snippets, assumptions, data dictionary)."
            ),
            "devops": (
                "Use runbook or architecture documentation format: Overview, Prerequisites, Step-by-Step Configuration, "
                "Validation Steps, Troubleshooting, Rollback Procedure, Monitoring Setup."
            ),
            "legal": (
                "Provide formatted legal text with clause numbering. Include a plain-language summary section. "
                "Highlight areas requiring customization or licensed attorney review."
            ),
            "startup": (
                "Use pitch deck or business plan format: Problem, Solution, Market, Business Model, Traction, "
                "Team, Financials, Ask/Round. Include appendix with detailed assumptions and sensitivity analysis."
            ),
            "architecture": (
                "Provide ADR-style documentation: Context, Problem, Constraints, Options Analysis, Decision, "
                "Consequences, Compliance Notes. Include Mermaid or ASCII diagrams where applicable."
            )
        }

        base_format = formats.get(
            analysis.domain,
            "Use clear markdown structure with hierarchical headers, bullet points for lists, "
            "and code blocks for technical content. Include summary and detailed sections."
        )

        modifiers = []
        if "Output format not specified" in analysis.missing_info:
            modifiers.append("The user did not specify a format; the default professional markdown structure above is applied.")
        if "Length or scope not specified" in analysis.missing_info:
            modifiers.append("Adjust section depth based on topic complexity; provide expandable detail sections.")

        if modifiers:
            base_format += "\n\n**Format Notes:**\n" + "\n".join(f"- {m}" for m in modifiers)

        return base_format

    def _generate_closing_instruction(self, analysis: PromptAnalysis) -> str:
        return (
            "Before finalizing, review your response against the requirements and constraints above. "
            "Ensure no critical aspect of the original request is unaddressed. "
            "If you encounter conflicting requirements, prioritize accuracy and completeness, and explicitly note the conflict. "
            "Deliver your best work as if this output will be reviewed by senior stakeholders and subject matter experts."
        )


# ═══════════════════════════════════════════════════════════════
# QUALITY EVALUATOR
# ═══════════════════════════════════════════════════════════════

class QualityEvaluator:
    """Multi-dimensional prompt quality assessment.

    Evaluates readability, structure, clarity, instruction density,
    and confidence to produce an overall quality score.
    """

    def __init__(self):
        self.manager = ModelManager()

    def evaluate(self, prompt: str, requirements: List[str], constraints: List[str], output_format: str) -> Dict[str, float]:
        scores = {}
        scores["readability_score"] = self._readability_score(prompt)
        scores["structure_score"] = self._structure_score(prompt, requirements, constraints, output_format)
        scores["clarity_score"] = self._clarity_score(prompt)
        scores["instruction_density"] = self._instruction_density(prompt)
        scores["confidence_score"] = self._confidence_score(prompt, requirements, constraints)
        scores["overall_score"] = (
            scores["readability_score"] * 0.15 +
            scores["structure_score"] * 0.25 +
            scores["clarity_score"] * 0.25 +
            scores["instruction_density"] * 0.20 +
            scores["confidence_score"] * 0.15
        )
        return scores

    def _readability_score(self, text: str) -> float:
        if TEXTSTAT_AVAILABLE:
            try:
                flesch = textstat.flesch_reading_ease(text)
                if flesch < 0:
                    score = 30
                elif flesch > 100:
                    score = 95
                else:
                    score = 40 + (flesch / 100) * 60
                return min(100, max(0, score))
            except Exception:
                pass

        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        words = re.findall(r'\b[a-zA-Z]+\b', text)
        if not sentences or not words:
            return 50.0

        avg_sentence_len = len(words) / len(sentences)
        avg_word_len = sum(len(w) for w in words) / len(words)
        sentence_score = max(0, 100 - abs(avg_sentence_len - 17) * 3)
        word_score = max(0, 100 - abs(avg_word_len - 5) * 10)
        return (sentence_score + word_score) / 2

    def _structure_score(self, prompt: str, requirements: List[str], constraints: List[str], output_format: str) -> float:
        score = 40.0
        headers = len(re.findall(r'#{1,3}\s+\w+', prompt))
        score += min(20, headers * 4)
        lists = len(re.findall(r'^\s*[-*•]\s+', prompt, re.MULTILINE))
        score += min(15, lists * 2)
        numbered = len(re.findall(r'^\s*\d+\.', prompt, re.MULTILINE))
        score += min(10, numbered * 2)
        score += min(10, len(requirements) * 1.5)
        score += min(5, len(constraints))
        return min(100, score)

    def _clarity_score(self, text: str) -> float:
        score = 60.0
        ambiguity_count = sum(1 for marker in AMBIGUITY_MARKERS if marker in text.lower())
        score -= ambiguity_count * 5

        directive_patterns = [
            r'\b(must|shall|required|ensure|verify|validate|confirm|guarantee)\b',
            r'\b(do not|must not|never|avoid|prohibit|exclude|refrain from)\b',
            r'\b(include|provide|generate|create|develop|design|implement|produce|deliver)\b',
            r'\b(specifically|precisely|exactly|in detail|comprehensively|thoroughly|rigorously)\b'
        ]
        for pattern in directive_patterns:
            matches = len(re.findall(pattern, text, re.IGNORECASE))
            score += matches * 2

        quantifiers = len(re.findall(
            r'\b\d+\s*(?:words?|pages?|sections?|items?|points?|steps?|minutes?|hours?|days?|lines?|characters?)\b',
            text, re.IGNORECASE
        ))
        score += quantifiers * 3

        return min(100, max(0, score))

    def _instruction_density(self, text: str) -> float:
        words = re.findall(r'\b[a-zA-Z]+\b', text)
        if not words:
            return 0.0

        instructional_verbs = [
            "analyze", "evaluate", "compare", "contrast", "synthesize", "create",
            "develop", "implement", "design", "write", "generate", "produce",
            "explain", "describe", "identify", "classify", "predict", "optimize",
            "refactor", "debug", "test", "validate", "verify", "document",
            "assess", "calculate", "derive", "construct", "propose", "recommend"
        ]
        verb_count = sum(1 for w in words if w.lower() in instructional_verbs)
        density = (verb_count / len(words)) * 100
        score = 100 - abs(density - 12) * 5
        return min(100, max(0, score))

    def _confidence_score(self, prompt: str, requirements: List[str], constraints: List[str]) -> float:
        prompt_lower = prompt.lower()
        prompt_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', prompt_lower))

        req_coverage = 0
        for req in requirements:
            req_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', req.lower()))
            if req_words and len(req_words & prompt_words) / len(req_words) > 0.3:
                req_coverage += 1
        req_score = (req_coverage / max(1, len(requirements))) * 50

        con_coverage = 0
        for con in constraints:
            con_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', con.lower()))
            if con_words and len(con_words & prompt_words) / len(con_words) > 0.3:
                con_coverage += 1
        con_score = (con_coverage / max(1, len(constraints))) * 50

        return req_score + con_score


# ═══════════════════════════════════════════════════════════════
# REFERENCE GENERATOR
# ═══════════════════════════════════════════════════════════════

class ReferenceGenerator:
    """Generate domain-appropriate reference suggestions."""

    def generate(self, domain: str, intent: str) -> List[str]:
        base_refs = DOMAIN_REFERENCES.get(domain, DOMAIN_REFERENCES["general"])

        intent_refs = {
            "technical_coding": [
                "Stack Overflow Developer Survey (annual)",
                "GitHub Copilot Best Practices Documentation",
                "Language-specific PEPs, RFCs, or ECMA Specifications"
            ],
            "analytical_research": [
                "Google Scholar Advanced Search Techniques",
                "PubMed/MEDLINE Database Search Strategies",
                "arXiv.org Preprint Server (relevant categories)"
            ],
            "business_strategy": [
                "Harvard Business Review Strategy Archives",
                "BCG/McKinsey Insights & Publications",
                "Gartner Hype Cycle & Magic Quadrant Reports"
            ],
            "instructional_howto": [
                "Diigo Education Repository",
                "Merlot Learning Object Repository",
                "YouTube EDU Creator Guidelines"
            ],
            "explanatory_learning": [
                "Khan Academy Pedagogy Guides",
                "Coursera Learning Design Framework",
                "W3Schools / MDN Web Docs Reference"
            ],
            "problem_solving": [
                "Polya's How to Solve It (Princeton University Press)",
                "Root Cause Analysis Handbook (ASQ Quality Press)",
                "TRIZ Innovation Methodology (Altshuller)"
            ],
            "data_analysis": [
                "Towards Data Science (Medium Publication)",
                "Kaggle Notebooks and Featured Datasets",
                "Tableau Best Practices Guide"
            ],
            "marketing_content": [
                "Copyblogger Content Marketing Guides",
                "Moz SEO Learning Center",
                "HubSpot Academy Certification Resources"
            ],
            "cybersecurity_audit": [
                "SANS Reading Room Whitepapers",
                "CVE/NVD Databases and Search Tools",
                "CIS Controls and Benchmarks (CISecurity.org)"
            ],
            "legal_drafting": [
                "A4ID Pro Bono Legal Resources",
                "ICLR Law Reports and Case Search",
                "Practical Law by Thomson Reuters"
            ],
            "devops_automation": [
                "GitLab CI/CD Documentation",
                "Kubernetes Best Practices (CNCF)",
                "AWS/Azure/GCP Well-Architected Frameworks"
            ],
            "startup_planning": [
                "Paul Graham Essays (paulgraham.com)",
                "First Round Review (firstround.com)",
                "a16z Podcast and Publications (a16z.com)"
            ],
            "system_architecture": [
                "Martin Fowler's Architecture Patterns (martinfowler.com)",
                "InfoQ Architecture and Design Articles",
                "ACM Queue Technical Articles"
            ]
        }

        additional = intent_refs.get(intent, [])
        combined = list(dict.fromkeys(base_refs + additional))
        return combined[:8]


# ═══════════════════════════════════════════════════════════════
# THOUGHT PROCESS GENERATOR
# ═══════════════════════════════════════════════════════════════

class ThoughtProcessGenerator:
    """Generate chain-of-thought subtasks for structured reasoning."""

    def generate(self, domain: str, intent: str, prompt: str) -> List[Dict[str, str]]:
        templates = {
            "technical_coding": [
                {
                    "description": "Decompose functional requirements into atomic operations and identify optimal data structures.",
                    "reasoning": "Understanding data flow and algorithmic requirements prevents architectural debt and ensures scalable solutions.",
                    "success_criteria": "Clear list of inputs, outputs, processing steps, and chosen data structures with Big-O justification."
                },
                {
                    "description": "Design interface and API contract before implementation.",
                    "reasoning": "Interface-first design clarifies boundaries, enables test-driven development, and improves maintainability.",
                    "success_criteria": "Defined function signatures, class interfaces, error contracts, and input validation rules."
                },
                {
                    "description": "Implement core logic with comprehensive error handling and edge case coverage.",
                    "reasoning": "Robust code must handle null inputs, boundary conditions, concurrency, and unexpected state gracefully.",
                    "success_criteria": "All requirements implemented, unit tests passing for happy path and edge cases, no unhandled exceptions."
                },
                {
                    "description": "Optimize for performance and security, then document assumptions.",
                    "reasoning": "Premature optimization is dangerous, but ignoring algorithmic complexity or security vectors is negligent.",
                    "success_criteria": "Time/space complexity documented, security checklist reviewed (injection, XSS, auth), inline documentation complete."
                }
            ],
            "analytical_research": [
                {
                    "description": "Frame the research question and identify the analytical lens.",
                    "reasoning": "A well-defined question prevents scope creep and ensures the analysis produces actionable rather than merely descriptive output.",
                    "success_criteria": "Clear research question, defined scope, identified methodology, and stated limitations."
                },
                {
                    "description": "Gather and evaluate evidence from authoritative sources.",
                    "reasoning": "Research quality depends on source credibility, recency, and relevance. Biased or outdated sources undermine validity.",
                    "success_criteria": "Minimum 3-5 high-quality sources identified, bias assessment completed, evidence mapped to claims."
                },
                {
                    "description": "Synthesize findings into a coherent argument with counter-considerations.",
                    "reasoning": "Strong research acknowledges limitations, alternative explanations, and conflicting evidence rather than cherry-picking.",
                    "success_criteria": "Balanced argument structure, explicit acknowledgment of limitations, logical flow from evidence to conclusion."
                },
                {
                    "description": "Format output according to disciplinary standards and cite properly.",
                    "reasoning": "Academic and professional credibility requires transparent attribution and adherence to style guides.",
                    "success_criteria": "Consistent citation style, complete reference list, plagiarism-free content, appropriate section structure."
                }
            ],
            "business_strategy": [
                {
                    "description": "Define the strategic problem and stakeholder landscape.",
                    "reasoning": "Strategy without context is guesswork. Understanding who decides, benefits, and is affected shapes viable recommendations.",
                    "success_criteria": "Problem statement in SMART format, stakeholder map, identified decision criteria and constraints."
                },
                {
                    "description": "Analyze market dynamics, competitive positioning, and internal capabilities.",
                    "reasoning": "External environment and internal resources must align for strategy to be executable. SWOT/VRIO/Porter frameworks provide structure.",
                    "success_criteria": "Market size/growth identified, 3+ competitors analyzed, internal capability gaps mapped, strategic options generated."
                },
                {
                    "description": "Develop prioritized recommendations with implementation roadmap.",
                    "reasoning": "Strategy is only valuable if executable. Recommendations need sequencing, resource allocation, and risk mitigation.",
                    "success_criteria": "Prioritized initiatives with ROI estimates, timeline with milestones, resource requirements, and risk register."
                },
                {
                    "description": "Define KPIs, governance, and feedback loops for continuous adaptation.",
                    "reasoning": "Static strategies fail in dynamic markets. Measurement and governance ensure the strategy evolves with reality.",
                    "success_criteria": "KPI framework with targets, review cadence defined, escalation triggers identified, contingency plans outlined."
                }
            ],
            "creative_writing": [
                {
                    "description": "Establish premise, tone, and narrative constraints.",
                    "reasoning": "Creative work needs boundaries to flourish. Genre conventions, word limits, and thematic requirements shape the creative space.",
                    "success_criteria": "Clear premise statement, defined tone/voice, identified genre conventions, character or thematic constraints noted."
                },
                {
                    "description": "Develop character arcs, conflict mechanics, and structural beats.",
                    "reasoning": "Compelling narratives require motivated characters, escalating conflict, and satisfying resolution architecture.",
                    "success_criteria": "Character profiles with motivations, conflict map (internal/external), three-act or equivalent structure outlined."
                },
                {
                    "description": "Draft scenes or sections with sensory detail and subtext.",
                    "reasoning": "Show, don't tell. Immersive writing engages senses, emotions, and imagination rather than stating facts.",
                    "success_criteria": "Vivid sensory language, subtextual layers, consistent voice, progressive tension, no info-dumping."
                },
                {
                    "description": "Revise for pacing, theme coherence, and emotional impact.",
                    "reasoning": "First drafts are discovery; revision is craft. Pacing, theme, and impact determine whether the work resonates.",
                    "success_criteria": "Smooth pacing with appropriate peaks/valleys, thematic threads resolved, emotional beats land, polished prose."
                }
            ],
            "general_conversation": [
                {
                    "description": "Identify the core intent and emotional subtext of the user's message.",
                    "reasoning": "Conversational AI must address both explicit questions and implicit needs (frustration, curiosity, urgency).",
                    "success_criteria": "Accurate paraphrase of user intent, identified emotional tone, acknowledged any unstated assumptions."
                },
                {
                    "description": "Retrieve and synthesize relevant knowledge while respecting uncertainty.",
                    "reasoning": "Conversational responses must be helpful but honest. Speculation should be labeled; knowledge gaps admitted.",
                    "success_criteria": "Factual claims verified or qualified, no hallucination of certainty, balanced perspective presented."
                },
                {
                    "description": "Structure response for clarity, engagement, and follow-up invitation.",
                    "reasoning": "Good conversation is bidirectional. The response should answer, educate, and invite further dialogue.",
                    "success_criteria": "Clear direct answer, supporting context provided, open-ended follow-up offered, appropriate tone maintained."
                }
            ]
        }

        subtasks = templates.get(intent)
        if not subtasks:
            domain_intent_map = {
                "coding": "technical_coding",
                "writing": "creative_writing",
                "business": "business_strategy",
                "research": "analytical_research"
            }
            mapped_intent = domain_intent_map.get(domain)
            subtasks = templates.get(mapped_intent) if mapped_intent else None

        if not subtasks:
            subtasks = [
                {
                    "description": f"Analyze the core request within the {domain} domain to identify explicit and implicit requirements.",
                    "reasoning": "Thorough requirement analysis prevents misalignment and ensures the response addresses the user's actual needs.",
                    "success_criteria": "All user requirements identified, ambiguities noted with interpretation rationale, scope clearly defined."
                },
                {
                    "description": f"Apply domain-appropriate methodology and best practices from {domain} standards.",
                    "reasoning": "Domain expertise ensures the response is credible, actionable, and aligned with professional norms.",
                    "success_criteria": "Relevant frameworks or methodologies applied, industry standards referenced, approach justified."
                },
                {
                    "description": "Synthesize a comprehensive response with clear structure and actionable detail.",
                    "reasoning": "Structured synthesis transforms analysis into value. Clear organization improves comprehension and usability.",
                    "success_criteria": "Logical flow, complete coverage of requirements, specific actionable content, appropriate depth."
                },
                {
                    "description": "Validate output against constraints, accuracy standards, and user context.",
                    "reasoning": "Quality assurance ensures the response is not just complete but correct, ethical, and appropriately scoped.",
                    "success_criteria": "All constraints respected, factual accuracy verified, tone appropriate, no critical omissions."
                }
            ]

        return subtasks


# ═══════════════════════════════════════════════════════════════
# PIPELINE ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════

class PromptEnhancementPipeline:
    """Orchestration layer for the full enhancement workflow.

    Handles:
        - End-to-end prompt processing
        - History management
        - Error handling with graceful degradation
        - JSON/markdown export formatting
    """

    def __init__(self):
        self.analyzer = PromptAnalyzer()
        self.enhancer = PromptEnhancer()
        self.history: List[Dict[str, Any]] = []
        self.max_history = int(os.getenv("MAX_HISTORY", "100"))

    def process(self, prompt: str, options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        options = options or {}

        try:
            analysis = self.analyzer.analyze(prompt)
            enhanced = self.enhancer.enhance(prompt, analysis)

            result = {
                "success": True,
                "original_prompt": prompt,
                "analysis": analysis.to_dict(),
                "enhanced": enhanced.to_dict(),
                "markdown_output": enhanced.to_markdown(),
                "metadata": {
                    "version": "1.0.0",
                    "model": "advanced-prompt-generator",
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }
            }

            self._add_to_history(result)
            return result

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            return {
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__,
                "original_prompt": prompt
            }

    def _add_to_history(self, result: Dict[str, Any]):
        entry = {
            "id": hashlib.md5(result["original_prompt"].encode()).hexdigest()[:12],
            "timestamp": result["metadata"]["timestamp"],
            "prompt_preview": (
                result["original_prompt"][:100] + "..."
                if len(result["original_prompt"]) > 100 else result["original_prompt"]
            ),
            "domain": result["analysis"]["domain"],
            "quality_score": result["enhanced"]["quality_score"]
        }
        self.history.append(entry)
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_history(self) -> List[Dict[str, Any]]:
        return self.history.copy()

    def clear_history(self):
        self.history.clear()


# ═══════════════════════════════════════════════════════════════
# CONVENIENCE API
# ═══════════════════════════════════════════════════════════════

def enhance_prompt(prompt: str, **options) -> Dict[str, Any]:
    """Single-call prompt enhancement for direct usage."""
    pipeline = PromptEnhancementPipeline()
    return pipeline.process(prompt, options)
