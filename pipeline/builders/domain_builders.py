from pipeline.personas import get_persona

def _build_base(prompt: str, domain: str, role: str, context: dict, constraints: list, verbosity: str) -> str:
    """Constructs the final prompt using the required hierarchy."""
    
    sections = [
        f"ROLE: You are a {role}.",
        f"OBJECTIVE: {prompt}",
    ]
    
    if context:
        sections.append(f"CONTEXT: {context}")
        
    if verbosity != "concise":
        sections.append("TASKS:\n- Analyze the objective thoroughly.\n- Plan the execution steps.\n- Deliver the final result clearly.")
        
    if constraints:
        sections.append(f"CONSTRAINTS:\n" + "\n".join(f"- {c}" for c in constraints))
        
    sections.append("QUALITY REQUIREMENTS: Maximize output quality, avoid fluff, maintain high token efficiency.")
    
    return "\n\n".join(sections)

def build_software_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("software_engineering")
    constraints = [
        "Prioritize architecture, scalability, and maintainability.",
        "Ensure high performance and security.",
        "Write clean, modular code.",
        "Avoid unnecessary theory or academic formatting."
    ]
    return _build_base(prompt, "software_engineering", role, context, constraints, verbosity)

def build_research_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("research")
    constraints = [
        "Prioritize evidence quality, methodology, and analytical rigor.",
        "Ensure source credibility and objective synthesis.",
        "Include critical analysis and mention limitations.",
        "Avoid coding-oriented instructions."
    ]
    return _build_base(prompt, "research", role, context, constraints, verbosity)

def build_creative_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("creative_writing")
    constraints = [
        "Prioritize emotional consistency, pacing, and originality.",
        "Maintain strong narrative structure and character depth.",
        "Avoid analytical rigidity and excessive constraints."
    ]
    return _build_base(prompt, "creative_writing", role, context, constraints, verbosity)

def build_business_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("business_strategy")
    constraints = [
        "Focus on actionable strategy and measurable outcomes.",
        "Prioritize ROI, market differentiation, and scalability.",
        "Use concise, professional business terminology without corporate jargon."
    ]
    return _build_base(prompt, "business_strategy", role, context, constraints, verbosity)

def build_ai_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("ai_ml")
    constraints = [
        "Focus on model architecture, training methodologies, and evaluation metrics.",
        "Address data quality, bias, and inference optimization.",
        "Use precise ML terminology."
    ]
    return _build_base(prompt, "ai_ml", role, context, constraints, verbosity)

def build_analytics_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("analytics")
    constraints = [
        "Focus on statistical significance, data integrity, and clear visualization strategies.",
        "Identify key trends, correlations, and actionable insights.",
        "Avoid speculative conclusions without data backing."
    ]
    return _build_base(prompt, "analytics", role, context, constraints, verbosity)

def build_marketing_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("marketing")
    constraints = [
        "Focus on target audience psychology, high conversion copy, and growth strategy.",
        "Prioritize ROI and brand positioning.",
        "Use industry-standard marketing frameworks."
    ]
    return _build_base(prompt, "marketing", role, context, constraints, verbosity)

def build_cooking_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("food_and_cooking")
    constraints = [
        "Focus on precise measurements, clear step-by-step techniques, and culinary best practices.",
        "Include flavor profiling and alternative ingredients.",
        "Use professional culinary terminology appropriately."
    ]
    return _build_base(prompt, "food_and_cooking", role, context, constraints, verbosity)

def build_cybersecurity_prompt(prompt: str, context: dict, verbosity: str) -> str:
    role = get_persona("cybersecurity")
    constraints = [
        "Focus on threat modeling, secure architecture, and strict vulnerability mitigation.",
        "Assume zero-trust environments.",
        "Adhere to industry standards (e.g., OWASP, NIST)."
    ]
    return _build_base(prompt, "cybersecurity", role, context, constraints, verbosity)

def build_generic_prompt(domain: str):
    def _builder(prompt: str, context: dict, verbosity: str) -> str:
        role = get_persona(domain)
        return _build_base(prompt, domain, role, context, [], verbosity)
    return _builder

def get_builder(domain: str):
    builders = {
        "software_engineering": build_software_prompt,
        "web_development": build_software_prompt,
        "devops": build_software_prompt,
        "research": build_research_prompt,
        "creative_writing": build_creative_prompt,
        "business_strategy": build_business_prompt,
        "ai_ml": build_ai_prompt,
        "analytics": build_analytics_prompt,
        "finance": build_analytics_prompt,
        "marketing": build_marketing_prompt,
        "food_and_cooking": build_cooking_prompt,
        "cybersecurity": build_cybersecurity_prompt
    }
    return builders.get(domain, build_generic_prompt(domain))
