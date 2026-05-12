import re
from typing import List, Dict, Optional
import spacy
from transformers import pipeline as hf_pipeline
from loguru import logger

SUPPORTED_DOMAINS = [
    "software_engineering", "web_development", "ai_ml",
    "cybersecurity", "devops", "ui_ux_design",
    "analytics", "research", "business_strategy", "finance",
    "creative_writing", "education", "automation", "productivity",
    "marketing", "food_and_cooking"
]

DETERMINISTIC_OVERRIDES = {
    r"\b(website|frontend|html|css|react|vue|svelte)\b": "web_development",
    r"\b(sorting visualizer|algorithm|data structure|c\+\+|java|python code|script)\b": "software_engineering",
    r"\b(research paper|literature review|methodology|hypothesis)\b": "research",
    r"\b(portfolio ui|user interface|wireframe|figma|ux|user experience)\b": "ui_ux_design",
    r"\b(machine learning|ml|neural network|deep learning|llm|transformer|ai|artificial intelligence)\b": "ai_ml",
    r"\b(cybersecurity|penetration test|vulnerability|firewall|exploit|malware)\b": "cybersecurity",
    r"\b(devops|docker|kubernetes|ci/cd|terraform|aws pipeline)\b": "devops",
    r"\b(analytics|data analysis|dashboard|tableau|metrics|kpi)\b": "analytics",
    r"\b(business strategy|go-to-market|revenue|startup|business model)\b": "business_strategy",
    r"\b(finance|investment|stock|portfolio management|trading)\b": "finance",
    r"\b(creative writing|story|novel|character arc|narrative)\b": "creative_writing",
    r"\b(education|lesson plan|curriculum|teaching|student)\b": "education",
    r"\b(automation|zapier|make.com|rpa|automate workflow)\b": "automation",
    r"\b(productivity|time management|pomodoro|notion template)\b": "productivity",
    r"\b(cook|recipe|food|meal|kitchen|idli|rice|dish|baking)\b": "food_and_cooking",
    r"\b(marketing|seo|campaign|advertising|growth hacking)\b": "marketing"
}

class DomainRouter:
    def __init__(self):
        # Upgrade spaCy model to en_core_web_md
        try:
            self.nlp = spacy.load("en_core_web_md")
        except OSError:
            logger.warning("en_core_web_md not found. Attempting to use en_core_web_sm or fallback.")
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                self.nlp = None

        try:
            self.classifier = hf_pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=-1)
        except Exception as e:
            logger.warning(f"HF pipeline load failed: {e}")
            self.classifier = None

    def route(self, text: str) -> str:
        # 1. Rule-Based Overrides (Highest Priority)
        text_lower = text.lower()
        for pattern, domain in DETERMINISTIC_OVERRIDES.items():
            if re.search(pattern, text_lower):
                logger.info(f"Domain router: Rule-based override matched -> {domain}")
                return domain

        scores = {d: 0.0 for d in SUPPORTED_DOMAINS}

        # 2. Keyword / spaCy Semantic Similarity
        if self.nlp:
            doc = self.nlp(text)
            for domain in SUPPORTED_DOMAINS:
                domain_doc = self.nlp(domain.replace("_", " "))
                if doc.has_vector and domain_doc.has_vector:
                    sim = doc.similarity(domain_doc)
                    scores[domain] += sim * 2.0

        # 3. Transformer Zero-Shot Classification
        if self.classifier:
            try:
                res = self.classifier(text, candidate_labels=SUPPORTED_DOMAINS, multi_label=False)
                best_label = res["labels"][0]
                best_score = res["scores"][0]
                scores[best_label] += best_score * 3.0
            except Exception as e:
                logger.debug(f"Transformer classification failed: {e}")

        best_domain = max(scores.items(), key=lambda x: x[1])
        if best_domain[1] > 0.0:
            return best_domain[0]
        
        return "software_engineering"  # Fallback default
