import time
from pipeline.engine import PromptOrchestrationEngine
from loguru import logger

def run_benchmarks():
    engine = PromptOrchestrationEngine()
    
    test_cases = [
        {"input": "make a sorting visualizer in react", "expected_domain": "software_engineering"},
        {"input": "research paper about the implications of LLMs in education", "expected_domain": "research"},
        {"input": "write a story about a cybernetic detective", "expected_domain": "creative_writing"},
        {"input": "analyze the q4 sales data and give me insights", "expected_domain": "analytics"},
        {"input": "design a portfolio ui layout", "expected_domain": "ui_ux_design"},
        {"input": "fix my python script it throws index out of bounds", "expected_domain": "software_engineering"},
    ]
    
    logger.info("Starting Benchmark Tests...")
    
    for idx, case in enumerate(test_cases):
        start_time = time.time()
        result = engine.process(case["input"])
        end_time = time.time()
        
        latency = end_time - start_time
        domain = result["enhanced"].get("domain")
        score = result["enhanced"].get("quality_score")
        
        passed = domain == case["expected_domain"] and score >= 85
        status = "PASSED" if passed else "FAILED"
        
        logger.info(f"Test {idx + 1}: {status}")
        logger.info(f"Input: {case['input']}")
        logger.info(f"Latency: {latency:.4f}s")
        logger.info(f"Expected Domain: {case['expected_domain']} | Actual: {domain}")
        logger.info(f"Quality Score: {score}")
        logger.info("-" * 40)

if __name__ == "__main__":
    run_benchmarks()
