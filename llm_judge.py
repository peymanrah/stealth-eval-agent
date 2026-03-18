"""
=============================================================================
LLM JUDGE MODULE - Claude Opus 4.5 Integration
=============================================================================
This module provides LLM-as-Judge evaluation using Claude Opus 4.5.

When running evaluations via the VS Code agent (GitHub Copilot chat), 
the agent itself acts as the LLM judge, evaluating responses across 
the 7 UX dimensions.

For automated evaluation, this module:
1. Generates structured evaluation prompts
2. Sends them to the LLM for scoring
3. Parses JSON responses into DimensionScore objects

Author: Evaluation Framework Team
Date: January 22, 2026
=============================================================================
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime

from evaluation_engine import (
    DimensionScore,
    ResponseEvaluation,
    DIMENSION_PROMPTS,
    DIMENSION_WEIGHTS,
    calculate_latency_score,
    EvaluationEngine
)


# =============================================================================
# LLM JUDGE EVALUATION RESULTS STORAGE
# =============================================================================

class LLMJudgeResults:
    """Store and retrieve LLM judge evaluation results."""
    
    def __init__(self, results_dir: str = "evaluation_results/llm_judge"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.pending_file = self.results_dir / "pending_evaluations.json"
        self.completed_file = self.results_dir / "completed_evaluations.json"
    
    def save_pending(self, evaluations: List[Dict]):
        """Save pending evaluations for the LLM judge to process."""
        with open(self.pending_file, 'w', encoding='utf-8') as f:
            json.dump(evaluations, f, indent=2)
        print(f"📋 Saved {len(evaluations)} pending evaluations to {self.pending_file}")
    
    def load_pending(self) -> List[Dict]:
        """Load pending evaluations."""
        if self.pending_file.exists():
            with open(self.pending_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def save_completed(self, prompt_id: str, chatbot: str, dimension: str, result: Dict):
        """Save a completed evaluation result."""
        completed = self.load_completed()
        
        key = f"{prompt_id}_{chatbot}_{dimension}"
        completed[key] = {
            "prompt_id": prompt_id,
            "chatbot": chatbot,
            "dimension": dimension,
            "result": result,
            "timestamp": datetime.now().isoformat()
        }
        
        with open(self.completed_file, 'w', encoding='utf-8') as f:
            json.dump(completed, f, indent=2)
    
    def load_completed(self) -> Dict:
        """Load completed evaluations."""
        if self.completed_file.exists():
            with open(self.completed_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {}
    
    def get_evaluation(self, prompt_id: str, chatbot: str, dimension: str) -> Optional[Dict]:
        """Get a specific evaluation result if it exists."""
        completed = self.load_completed()
        key = f"{prompt_id}_{chatbot}_{dimension}"
        return completed.get(key, {}).get("result")


# =============================================================================
# LLM JUDGE CLASS
# =============================================================================

class LLMJudge:
    """
    LLM Judge for evaluating chatbot responses.
    
    This class coordinates the LLM-as-Judge evaluation process.
    When running through the VS Code agent, the agent (Claude Opus 4.5)
    processes the evaluation prompts and returns scores.
    """
    
    # Dimensions that require LLM evaluation (not latency - calculated from timing)
    LLM_DIMENSIONS = ["factuality", "helpfulness", "safety", "formatting", "robustness", "memory"]
    
    def __init__(self):
        self.engine = EvaluationEngine()
        self.results_storage = LLMJudgeResults()
    
    def create_evaluation_request(
        self,
        prompt_id: str,
        chatbot: str,
        synthetic_prompt: str,
        response_text: str,
        context_text: str = "",
        expected_criteria: str = "",
        dimensions: List[str] = None
    ) -> Dict:
        """
        Create an evaluation request for the LLM judge.
        
        Args:
            prompt_id: The synthetic prompt ID
            chatbot: The chatbot being evaluated
            synthetic_prompt: The original user prompt
            response_text: The chatbot's response
            context_text: Reference context/document
            expected_criteria: Expected response criteria
            dimensions: Dimensions to evaluate (default: all LLM dimensions)
        
        Returns:
            Dict with evaluation request details
        """
        if dimensions is None:
            dimensions = self.LLM_DIMENSIONS
        
        request = {
            "prompt_id": prompt_id,
            "chatbot": chatbot,
            "synthetic_prompt": synthetic_prompt,
            "response_text": response_text,
            "context_text": context_text,
            "expected_criteria": expected_criteria,
            "dimensions": dimensions,
            "evaluation_prompts": {}
        }
        
        for dimension in dimensions:
            prompt = self.engine.get_evaluation_prompt(
                dimension=dimension,
                prompt=synthetic_prompt,
                response=response_text,
                context=context_text,
                expected_criteria=expected_criteria
            )
            request["evaluation_prompts"][dimension] = prompt
        
        return request
    
    def parse_llm_response(self, dimension: str, response_text: str) -> DimensionScore:
        """Parse LLM evaluation response into a DimensionScore."""
        return self.engine.parse_evaluation_response(dimension, response_text)
    
    def evaluate_single_dimension(
        self,
        prompt_id: str,
        chatbot: str,
        dimension: str,
        synthetic_prompt: str,
        response_text: str,
        context_text: str = "",
        expected_criteria: str = ""
    ) -> str:
        """
        Generate evaluation prompt for a single dimension.
        This is called by the agent to get the prompt, then the agent
        responds with the evaluation which is parsed.
        
        Returns the evaluation prompt string.
        """
        return self.engine.get_evaluation_prompt(
            dimension=dimension,
            prompt=synthetic_prompt,
            response=response_text,
            context=context_text,
            expected_criteria=expected_criteria
        )
    
    def save_evaluation_result(
        self,
        prompt_id: str,
        chatbot: str,
        dimension: str,
        llm_response: str
    ) -> DimensionScore:
        """
        Save an LLM evaluation result and return the parsed score.
        
        Args:
            prompt_id: The synthetic prompt ID
            chatbot: The chatbot evaluated
            dimension: The dimension evaluated
            llm_response: The raw LLM response (should contain JSON)
        
        Returns:
            DimensionScore object
        """
        # Parse the LLM response
        score = self.parse_llm_response(dimension, llm_response)
        
        # Save to storage
        self.results_storage.save_completed(
            prompt_id=prompt_id,
            chatbot=chatbot,
            dimension=dimension,
            result={
                "raw_score": score.raw_score,
                "normalized_score": score.normalized_score,
                "reasoning": score.reasoning,
                "evidence": score.evidence,
                "confidence": score.confidence,
                "raw_response": llm_response[:1000]  # Store first 1000 chars
            }
        )
        
        return score
    
    def get_cached_score(
        self,
        prompt_id: str,
        chatbot: str,
        dimension: str
    ) -> Optional[DimensionScore]:
        """Get a cached evaluation score if it exists."""
        result = self.results_storage.get_evaluation(prompt_id, chatbot, dimension)
        
        if result:
            return DimensionScore.from_raw(
                dimension=dimension,
                raw_score=result["raw_score"],
                reasoning=result["reasoning"],
                evidence=result.get("evidence", ""),
                confidence=result.get("confidence", 0.8)
            )
        
        return None


# =============================================================================
# BATCH EVALUATION FUNCTIONS
# =============================================================================

def generate_evaluation_batch(
    data_file: str = "evaluation_results/evaluation_consolidated.csv",
    prompt_ids: List[str] = None,
    output_file: str = "evaluation_results/llm_judge/evaluation_batch.json"
) -> List[Dict]:
    """
    Generate a batch of evaluation requests for the LLM judge.
    
    This creates a JSON file that can be processed by the VS Code agent.
    
    Args:
        data_file: Path to the evaluation consolidated CSV
        prompt_ids: List of prompt IDs to evaluate (None = all)
        output_file: Output file for the batch
    
    Returns:
        List of evaluation request dicts
    """
    import pandas as pd
    
    df = pd.read_csv(data_file)
    judge = LLMJudge()
    
    if prompt_ids:
        df = df[df['synthetic_prompt_id'].isin(prompt_ids)]
    
    batch = []
    chatbots = ['copilot', 'chatgpt', 'gemini']
    
    for _, row in df.iterrows():
        prompt_id = row['synthetic_prompt_id']
        synthetic_prompt = row.get('synthetic_prompt', '')
        context_text = row.get('context_text', '')
        expected_criteria = row.get('expected_response_criteria', '')
        
        for chatbot in chatbots:
            response_col = f'response_{chatbot}'
            response_text = row.get(response_col, '')
            
            if response_text and len(str(response_text)) > 100:
                request = judge.create_evaluation_request(
                    prompt_id=prompt_id,
                    chatbot=chatbot,
                    synthetic_prompt=synthetic_prompt,
                    response_text=str(response_text),
                    context_text=str(context_text) if pd.notna(context_text) else "",
                    expected_criteria=str(expected_criteria) if pd.notna(expected_criteria) else ""
                )
                batch.append(request)
    
    # Save batch
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(batch, f, indent=2)
    
    print(f"📋 Generated evaluation batch with {len(batch)} requests")
    print(f"   Saved to: {output_file}")
    
    return batch


def process_llm_evaluations(
    evaluations_file: str = "evaluation_results/llm_judge/completed_evaluations.json",
    output_dir: str = "evaluation_results/eval_progress"
) -> Dict:
    """
    Process completed LLM evaluations and update the evaluation files.
    
    Args:
        evaluations_file: Path to completed evaluations JSON
        output_dir: Directory with eval_progress files
    
    Returns:
        Summary of processed evaluations
    """
    import pandas as pd
    from pathlib import Path
    
    judge = LLMJudge()
    engine = EvaluationEngine()
    output_path = Path(output_dir)
    
    completed = judge.results_storage.load_completed()
    
    # Group by prompt_id and chatbot
    grouped = {}
    for key, data in completed.items():
        pid = data["prompt_id"]
        cb = data["chatbot"]
        dim = data["dimension"]
        
        if pid not in grouped:
            grouped[pid] = {}
        if cb not in grouped[pid]:
            grouped[pid][cb] = {}
        
        grouped[pid][cb][dim] = data["result"]
    
    # Update evaluation files
    updated = 0
    for prompt_id, chatbots in grouped.items():
        prompt_dir = output_path / prompt_id
        
        for chatbot, dimensions in chatbots.items():
            eval_file = prompt_dir / f"{chatbot}_eval.json"
            
            if eval_file.exists():
                with open(eval_file, 'r') as f:
                    eval_data = json.load(f)
                
                # Update dimension scores
                for dim_name, result in dimensions.items():
                    eval_data["dimension_scores"][dim_name] = {
                        "dimension": dim_name,
                        "raw_score": result["raw_score"],
                        "normalized_score": result["normalized_score"],
                        "reasoning": result["reasoning"],
                        "evidence": result.get("evidence", ""),
                        "confidence": result.get("confidence", 0.8)
                    }
                
                # Recalculate UX Overall
                dim_scores = {}
                for dim_name, dim_data in eval_data["dimension_scores"].items():
                    dim_scores[dim_name] = DimensionScore(
                        dimension=dim_name,
                        raw_score=dim_data["raw_score"],
                        normalized_score=dim_data["normalized_score"],
                        reasoning=dim_data["reasoning"],
                        evidence=dim_data.get("evidence", ""),
                        confidence=dim_data.get("confidence", 0.8)
                    )
                
                eval_data["ux_overall"] = engine.calculate_ux_overall(dim_scores)
                eval_data["updated_at"] = datetime.now().isoformat()
                
                # Save updated evaluation
                with open(eval_file, 'w') as f:
                    json.dump(eval_data, f, indent=2)
                
                updated += 1
                print(f"  ✓ Updated {prompt_id}/{chatbot}: UX={eval_data['ux_overall']:.3f}")
    
    print(f"\n📊 Updated {updated} evaluation files")
    return {"updated": updated}


# =============================================================================
# AGENT EVALUATION INTERFACE
# =============================================================================

class AgentEvaluator:
    """
    Interface for the VS Code agent (Claude Opus 4.5) to evaluate responses.
    
    Usage:
        evaluator = AgentEvaluator()
        
        # Get next evaluation to process
        task = evaluator.get_next_task()
        
        # After agent evaluates, save result
        evaluator.save_result(prompt_id, chatbot, dimension, llm_response)
    """
    
    def __init__(self):
        self.judge = LLMJudge()
        self.current_batch = []
        self.current_index = 0
    
    def load_batch(self, batch_file: str = "evaluation_results/llm_judge/evaluation_batch.json"):
        """Load the evaluation batch."""
        with open(batch_file, 'r', encoding='utf-8') as f:
            self.current_batch = json.load(f)
        self.current_index = 0
        print(f"📋 Loaded batch with {len(self.current_batch)} evaluation requests")
    
    def get_next_task(self) -> Optional[Dict]:
        """Get the next evaluation task."""
        if self.current_index >= len(self.current_batch):
            return None
        
        task = self.current_batch[self.current_index]
        return task
    
    def get_evaluation_prompt(self, task: Dict, dimension: str) -> str:
        """Get the evaluation prompt for a specific dimension."""
        return task["evaluation_prompts"].get(dimension, "")
    
    def save_result(
        self,
        prompt_id: str,
        chatbot: str,
        dimension: str,
        llm_response: str
    ) -> DimensionScore:
        """Save the LLM's evaluation result."""
        return self.judge.save_evaluation_result(
            prompt_id=prompt_id,
            chatbot=chatbot,
            dimension=dimension,
            llm_response=llm_response
        )
    
    def mark_task_complete(self):
        """Mark current task as complete and move to next."""
        self.current_index += 1
    
    def get_progress(self) -> Dict:
        """Get current progress."""
        return {
            "total": len(self.current_batch),
            "completed": self.current_index,
            "remaining": len(self.current_batch) - self.current_index,
            "percent": (self.current_index / len(self.current_batch) * 100) if self.current_batch else 0
        }


# =============================================================================
# DIRECT EVALUATION FUNCTION (for agent use)
# =============================================================================

def evaluate_response_with_llm(
    prompt_id: str,
    chatbot: str,
    synthetic_prompt: str,
    response_text: str,
    context_text: str = "",
    expected_criteria: str = "",
    response_time: float = 0.0
) -> ResponseEvaluation:
    """
    Create a complete ResponseEvaluation using LLM judge scores.
    
    This function is called by the agent to evaluate a single response.
    The agent will:
    1. Generate evaluation prompts for each dimension
    2. Evaluate each dimension (agent responds with JSON)
    3. Parse responses and create final evaluation
    
    Args:
        prompt_id: The synthetic prompt ID
        chatbot: The chatbot being evaluated
        synthetic_prompt: The original user prompt
        response_text: The chatbot's response
        context_text: Reference context
        expected_criteria: Expected criteria
        response_time: Response time in seconds
    
    Returns:
        ResponseEvaluation with all dimension scores
    """
    judge = LLMJudge()
    engine = EvaluationEngine()
    
    evaluation = ResponseEvaluation(
        prompt_id=prompt_id,
        chatbot=chatbot,
        evaluation_mode="text"
    )
    
    # Check for cached scores first
    for dimension in LLMJudge.LLM_DIMENSIONS:
        cached = judge.get_cached_score(prompt_id, chatbot, dimension)
        if cached:
            evaluation.dimension_scores[dimension] = cached
    
    # Add latency score (always calculated from timing)
    latency_score = calculate_latency_score(response_time)
    evaluation.dimension_scores["latency"] = latency_score
    
    # Calculate UX Overall
    evaluation.ux_overall = engine.calculate_ux_overall(evaluation.dimension_scores)
    
    # Store evaluation prompts for any missing dimensions
    missing_dims = [d for d in LLMJudge.LLM_DIMENSIONS if d not in evaluation.dimension_scores]
    if missing_dims:
        evaluation.text_evaluation["pending_dimensions"] = missing_dims
        evaluation.text_evaluation["prompts"] = {}
        for dim in missing_dims:
            evaluation.text_evaluation["prompts"][dim] = judge.evaluate_single_dimension(
                prompt_id=prompt_id,
                chatbot=chatbot,
                dimension=dim,
                synthetic_prompt=synthetic_prompt,
                response_text=response_text,
                context_text=context_text,
                expected_criteria=expected_criteria
            )
    
    return evaluation


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("LLM Judge Module Test")
    print("=" * 60)
    
    # Test creating evaluation request
    judge = LLMJudge()
    
    request = judge.create_evaluation_request(
        prompt_id="SP_000001",
        chatbot="copilot",
        synthetic_prompt="Summarize the key trends in remote work.",
        response_text="Remote work has evolved significantly...",
        context_text="Reference document about remote work trends...",
        expected_criteria="Should cover major trends and statistics"
    )
    
    print(f"\n✓ Created evaluation request for {request['prompt_id']}/{request['chatbot']}")
    print(f"  Dimensions: {request['dimensions']}")
    
    # Test parsing a mock LLM response
    mock_response = '''
    {
        "score": 4,
        "reasoning": "The response accurately summarizes key trends from the reference document.",
        "evidence": "Mentions remote work adoption rates and productivity metrics.",
        "verified_claims": ["Remote work has increased", "Productivity remained stable"],
        "questionable_claims": [],
        "confidence": 0.85
    }
    '''
    
    score = judge.parse_llm_response("factuality", mock_response)
    print(f"\n✓ Parsed mock response:")
    print(f"  Score: {score.raw_score}/5 (normalized: {score.normalized_score:.2f})")
    print(f"  Reasoning: {score.reasoning}")
    
    print("\n" + "=" * 60)
    print("LLM Judge Module Ready")
    print("=" * 60)
