import spacy
import re
from loguru import logger

class IntentClassifier:
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_md")
        except OSError:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                self.nlp = None

        self.intent_patterns = {
            "web_app_generation": r"\b(make a website|build an app|create a web app)\b",
            "analytical_research": r"\b(research paper|analyze|investigate|study)\b",
            "debugging": r"\b(fix my code|debug|solve error|issue)\b",
            "interface_optimization": r"\b(improve ui|make it look better|ui design|ux)\b",
            "narrative_generation": r"\b(write a story|tell a tale|creative writing)\b",
            "business_analytics": r"\b(analyze sales|business metrics|roi|conversion)\b"
        }

    def extract_intent(self, text: str) -> str:
        text_lower = text.lower()
        for intent, pattern in self.intent_patterns.items():
            if re.search(pattern, text_lower):
                return intent
        
        # NLP based extraction (verbs + direct objects, NER, dependency parsing)
        if self.nlp:
            doc = self.nlp(text)
            
            # NER extraction (optional logging or appending to intent for context)
            entities = [ent.text for ent in doc.ents]
            if entities:
                logger.debug(f"Extracted Entities: {entities}")
            
            # Noun Chunk extraction
            chunks = [chunk.text for chunk in doc.noun_chunks]
            if chunks:
                logger.debug(f"Noun Chunks: {chunks}")

            # Action phrase via dependency parsing
            action_phrases = []
            for token in doc:
                if token.pos_ == "VERB":
                    dobj = [child for child in token.children if child.dep_ in ("dobj", "pobj")]
                    if dobj:
                        action_phrases.append(f"{token.lemma_} {dobj[0].lemma_}")
            
            if action_phrases:
                return action_phrases[0]
                
        return "general_inquiry"

class ComplexityEstimator:
    def estimate(self, text: str) -> str:
        words = text.split()
        word_count = len(words)
        
        has_constraints = bool(re.search(r"(must|should|require|constraint|only|without|always|never)", text.lower()))
        has_multiple_parts = bool(re.search(r"(first|second|and then|finally|1\.|2\.)", text.lower()))
        
        score = 0
        if word_count > 50: score += 1
        if word_count > 150: score += 1
        if has_constraints: score += 1
        if has_multiple_parts: score += 1
        
        if score <= 1:
            return "simple"
        elif score <= 2:
            return "moderate"
        else:
            return "complex"
