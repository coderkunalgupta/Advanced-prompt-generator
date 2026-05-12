from pipeline.engine import PromptOrchestrationEngine

# Expose as PromptEnhancementPipeline for backwards compatibility with the CLI/Server
PromptEnhancementPipeline = PromptOrchestrationEngine

def enhance_prompt(prompt: str) -> dict:
    engine = PromptOrchestrationEngine()
    return engine.process(prompt)
