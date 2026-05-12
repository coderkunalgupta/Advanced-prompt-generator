from pipeline.router import DomainRouter
from pipeline.classifier import IntentClassifier, ComplexityEstimator
from pipeline.personas import get_persona
from pipeline.builders.domain_builders import get_builder
from pipeline.optimizer import TokenOptimizer
from pipeline.inference import ContextInferenceEngine
from pipeline.compression import CompressionEngine
from pipeline.evaluation import QualityEvaluator
from loguru import logger
import time

class PromptOrchestrationEngine:
    def __init__(self):
        logger.info("Initializing PromptOrchestrationEngine...")
        self.router = DomainRouter()
        self.classifier = IntentClassifier()
        self.estimator = ComplexityEstimator()
        self.optimizer = TokenOptimizer()
        self.inference = ContextInferenceEngine()
        self.compression = CompressionEngine()
        self.evaluator = QualityEvaluator()
        self.history = []

    def process(self, raw_prompt: str, options: dict = None) -> dict:
        start_time = time.time()
        try:
            # 1. Optimize input
            optimized_input = self.optimizer.optimize_instructions(raw_prompt)
            
            # 2. Domain Routing & Overrides
            domain_override = options.get("domain_hint") if options else None
            if domain_override and domain_override != "auto":
                domain = domain_override
            else:
                domain = self.router.route(optimized_input)
            
            # 3. Intent Extraction
            intent = self.classifier.extract_intent(optimized_input)
            
            # 4. Complexity Estimation
            complexity = self.estimator.estimate(optimized_input)
            
            # 5. Token Efficiency & Verbosity
            verbosity = self.optimizer.determine_verbosity(complexity, domain)
            
            # 6. Context Inference
            context = self.inference.infer(optimized_input, domain)
            
            # 7. Persona Selection
            persona = get_persona(domain)
            
            # 8. Domain-Specific Builder
            builder = get_builder(domain)
            draft_prompt = builder(optimized_input, context, verbosity)
            
            # 9. Compression Engine
            final_prompt = self.compression.compress(draft_prompt)
            
            # 10. Quality Scoring
            scores = self.evaluator.evaluate(optimized_input, final_prompt, domain)
            quality_val = scores["overall_score"] * 10
            readability_val = scores["clarity"] * 10
            confidence_val = scores["specificity"] * 10
            
            processing_time = int((time.time() - start_time) * 1000)
            
            result = {
                "success": True,
                "analysis": {
                    "domain": domain,
                    "intent": intent,
                    "quality": quality_val,
                    "readability": readability_val,
                    "complexity": complexity,
                    "persona": persona,
                    "confidence": confidence_val,
                    "verbosity": verbosity
                },
                "enhanced_prompt": final_prompt,
                "requirements": ["Refer to objective", "Follow constraints"],
                "constraints": ["Token efficiency prioritized"],
                "output_format": "Markdown",
                "references": [f"Domain context: {domain}"],
                "thought_process": [{"description": "Pipeline execution", "reasoning": "Standard flow", "success_criteria": "Prompt generated"}],
                "metadata": {
                    "processing_time_ms": processing_time,
                    "original_length": len(raw_prompt)
                },
                "error": None,
                "id": str(time.time()),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "prompt_preview": raw_prompt[:50] + "..."
            }
            
            self.history.append(result)
            return result
            
        except Exception as e:
            logger.error(f"Engine processing failed: {e}")
            processing_time = int((time.time() - start_time) * 1000)
            return {
                "success": False,
                "analysis": None,
                "enhanced_prompt": None,
                "metadata": {"processing_time_ms": processing_time},
                "error": {"message": str(e)}
            }

    def get_history(self):
        return self.history
        
    def clear_history(self):
        self.history = []
