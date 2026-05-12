class ContextInferenceEngine:
    def infer(self, text: str, domain: str) -> dict:
        context = {
            "target_audience": "General audience",
            "probable_environment": "Standard execution",
            "assumptions": []
        }
        
        text_lower = text.lower()
        
        if domain in ["software_engineering", "web_development", "devops"]:
            context["target_audience"] = "Software Engineers / Technical Reviewers"
            context["probable_environment"] = "Production-grade codebase"
            if "react" in text_lower or "frontend" in text_lower:
                context["assumptions"].append("Assumed modern web frontend ecosystem (e.g., Node.js, Webpack/Vite). [UNCERTAIN]")
            
        elif domain == "research":
            context["target_audience"] = "Academic Peers / Researchers"
            context["assumptions"].append("Assumes formal academic tone required. [UNCERTAIN]")
            
        elif domain == "business_strategy":
            context["target_audience"] = "Executive / C-Suite Leadership"
            context["assumptions"].append("Focus on high-level impact over micro-details. [UNCERTAIN]")
            
        return context
