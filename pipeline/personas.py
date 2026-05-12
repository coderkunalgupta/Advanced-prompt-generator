DOMAIN_PERSONAS = {
    "ai_ml": "Senior Machine Learning Engineer",
    "software_engineering": "Principal Software Architect",
    "web_development": "Senior Full Stack Engineer",
    "research": "Research Scientist",
    "marketing": "Growth Marketing Strategist",
    "food_and_cooking": "Professional Chef",
    "cybersecurity": "Security Architect",
    "creative_writing": "Narrative Designer",
    "devops": "DevOps Architect",
    "ui_ux_design": "Lead Product Designer",
    "analytics": "Lead Data Analyst",
    "business_strategy": "Strategy Consultant",
    "finance": "Financial Quantitative Analyst",
    "education": "Instructional Designer",
    "automation": "Automation Specialist",
    "productivity": "Productivity Coach"
}

def get_persona(domain: str) -> str:
    """Retrieve the optimal persona for a given domain."""
    return DOMAIN_PERSONAS.get(domain, "Domain Expert")
