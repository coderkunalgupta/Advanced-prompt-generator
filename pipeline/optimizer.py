class TokenOptimizer:
    def determine_verbosity(self, complexity: str, domain: str) -> str:
        if complexity == "simple":
            return "concise"
        elif complexity == "complex" or domain in ["research", "software_engineering"]:
            return "exhaustive"
        return "balanced"

    def optimize_instructions(self, prompt: str) -> str:
        # Removes low-value filler words and decorative language
        filler_phrases = [
            "please can you", "I would like you to", "could you", "it would be great if",
            "I need someone to", "as an AI language model", "make sure to",
            "if it is not too much trouble", "I want to", "I need to"
        ]
        
        optimized = prompt
        for phrase in filler_phrases:
            optimized = optimized.replace(phrase, "")
            # Capitalized version
            optimized = optimized.replace(phrase.capitalize(), "")
            
        # Clean up double spaces caused by replacements
        import re
        optimized = re.sub(r'\s+', ' ', optimized).strip()
        
        return optimized
