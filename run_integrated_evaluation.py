"""
=============================================================================
INTEGRATED EVALUATION RUNNER - Main Orchestrator
=============================================================================
Integrates stealth browser agent with evaluation framework.

Features:
- --eval flag to enable/disable evaluation (True/False)
- Auto-detection of existing screenshots
- Stealth agent triggered only if data missing
- Per-prompt progress saving
- Aggregated UX Overall calculation
- Dual-mode evaluation (text + visual)

Usage:
    # Run capture + evaluation for prompts 100-110
    python run_integrated_evaluation.py --start 100 --end 110 --eval True
    
    # Run capture only (no evaluation)
    python run_integrated_evaluation.py --start 100 --end 110 --eval False
    
    # Run evaluation only on existing data
    python run_integrated_evaluation.py --eval-only --start 100 --end 110
    
    # Aggregate results only
    python run_integrated_evaluation.py --aggregate-only

Author: Evaluation Framework Team
Date: January 22, 2026
=============================================================================
"""

import asyncio
import argparse
import csv
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Import evaluation framework modules
from evaluation_engine import (
    EvaluationEngine, 
    DimensionScore,
    ResponseEvaluation,
    PromptEvaluation,
    create_evaluation_prompts_batch,
    process_evaluation_results,
    calculate_latency_score,
    DIMENSION_WEIGHTS
)
from visual_feature_extractor import (
    VisualFeatureExtractor,
    VisualFeatures,
    TextBasedFeatureExtractor
)
from evaluation_progress import (
    EvaluationProgressManager,
    PromptProgress
)
from score_aggregator import (
    ScoreAggregator,
    FileBasedAggregator,
    GlobalAggregation
)


# =============================================================================
# CONFIGURATION
# =============================================================================

# Minimum response length to consider valid (avoid errors/empty responses)
MIN_VALID_RESPONSE_LENGTH = 100

DEFAULT_CONFIG = {
    "screenshots_dir": "evaluation_results/screenshots",
    "progress_dir": "evaluation_results/eval_progress",
    "results_dir": "evaluation_results",
    "input_csv": "synthetic_prompts/synthetic_prompts_v4_enhanced_*.csv",
    "consolidated_csv": "evaluation_results/evaluation_consolidated.csv",
    "chatbots": ["copilot", "chatgpt", "gemini"],
    "eval_mode": "dual",  # "text", "visual", or "dual"
    "trim_percentage": 0.10
}


# =============================================================================
# SCREENSHOT MANAGER
# =============================================================================

class ScreenshotManager:
    """
    Manages screenshot detection and validation.
    """
    
    def __init__(self, screenshots_dir: str = "evaluation_results/screenshots"):
        self.screenshots_dir = Path(screenshots_dir)
    
    def get_screenshot_paths(self, prompt_id: str, chatbot: str) -> List[str]:
        """Get all screenshot paths for a prompt/chatbot."""
        prompt_dir = self.screenshots_dir / prompt_id / chatbot
        if not prompt_dir.exists():
            return []
        return sorted([str(p) for p in prompt_dir.glob("*.png")])
    
    def screenshots_exist(self, prompt_id: str, chatbot: str = None) -> bool:
        """
        Check if screenshots exist for a prompt.
        
        Args:
            prompt_id: The synthetic prompt ID
            chatbot: Optional specific chatbot to check (default: check all)
        """
        prompt_dir = self.screenshots_dir / prompt_id
        
        if not prompt_dir.exists():
            return False
        
        if chatbot:
            chatbot_dir = prompt_dir / chatbot
            return chatbot_dir.exists() and len(list(chatbot_dir.glob("*.png"))) > 0
        
        # Check all chatbots
        for cb in ["copilot", "chatgpt", "gemini"]:
            cb_dir = prompt_dir / cb
            if cb_dir.exists() and len(list(cb_dir.glob("*.png"))) > 0:
                return True
        
        return False
    
    def get_available_chatbots(self, prompt_id: str) -> List[str]:
        """Get list of chatbots with available screenshots for a prompt."""
        available = []
        prompt_dir = self.screenshots_dir / prompt_id
        
        if not prompt_dir.exists():
            return available
        
        for chatbot in ["copilot", "chatgpt", "gemini"]:
            chatbot_dir = prompt_dir / chatbot
            if chatbot_dir.exists() and len(list(chatbot_dir.glob("*.png"))) > 0:
                available.append(chatbot)
        
        return available
    
    def get_prompts_with_screenshots(self) -> List[str]:
        """Get all prompt IDs that have screenshots."""
        prompts = []
        
        if not self.screenshots_dir.exists():
            return prompts
        
        for prompt_dir in self.screenshots_dir.iterdir():
            if prompt_dir.is_dir() and prompt_dir.name.startswith("SP_"):
                prompts.append(prompt_dir.name)
        
        return sorted(prompts)


# =============================================================================
# DATA LOADER
# =============================================================================

class DataLoader:
    """
    Loads and manages prompt/response data from CSV files.
    """
    
    def __init__(
        self, 
        consolidated_csv: str = "evaluation_results/evaluation_consolidated.csv"
    ):
        self.consolidated_csv = Path(consolidated_csv)
        self._data_cache: Dict[str, Dict] = {}
    
    def load_data(self) -> Dict[str, Dict]:
        """
        Load all data from the consolidated CSV.
        
        Returns:
            Dict mapping prompt_id to full row data
        """
        if self._data_cache:
            return self._data_cache
        
        if not self.consolidated_csv.exists():
            print(f"Warning: CSV not found: {self.consolidated_csv}")
            return {}
        
        with open(self.consolidated_csv, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                prompt_id = row.get('synthetic_prompt_id', '')
                if prompt_id:
                    self._data_cache[prompt_id] = row
        
        return self._data_cache
    
    def get_prompt_data(self, prompt_id: str) -> Optional[Dict]:
        """Get data for a specific prompt."""
        data = self.load_data()
        return data.get(prompt_id)
    
    def get_response(self, prompt_id: str, chatbot: str) -> str:
        """Get chatbot response for a prompt."""
        row = self.get_prompt_data(prompt_id)
        if row:
            return row.get(f'response_{chatbot}', '')
        return ''
    
    def get_response_time(self, prompt_id: str, chatbot: str) -> float:
        """Get response time for a prompt."""
        row = self.get_prompt_data(prompt_id)
        if row:
            try:
                return float(row.get(f'response_time_seconds_{chatbot}', 0))
            except (ValueError, TypeError):
                return 0.0
        return 0.0
    
    def get_prompt_ids_in_range(self, start_id: int, end_id: int) -> List[str]:
        """Get prompt IDs within a numeric range."""
        data = self.load_data()
        matching = []
        
        for prompt_id in data.keys():
            try:
                # Extract numeric part from SP_XXXXXX
                num = int(prompt_id.replace('SP_', ''))
                if start_id <= num <= end_id:
                    matching.append(prompt_id)
            except ValueError:
                continue
        
        return sorted(matching)
    
    def get_synthetic_prompt_data(self, prompt_id: str) -> Optional[Dict]:
        """
        Load prompt data from synthetic prompts file when CSV response data is missing.
        This enables visual-only evaluation on prompts with screenshots but no text responses.
        
        Returns:
            Dict with minimal prompt data or None
        """
        # Try to load from synthetic prompts v4 enhanced file
        synthetic_csv = Path("synthetic_prompts/synthetic_prompts_v4_enhanced_20260109_192355.csv")
        
        if not synthetic_csv.exists():
            # Try alternative paths
            for alt_path in [
                "synthetic_prompts/synthetic_prompts_v4_enhanced_20260109_191516.csv",
                "synthetic_prompts/synthetic_prompts_v3_20260109_173031.csv",
            ]:
                if Path(alt_path).exists():
                    synthetic_csv = Path(alt_path)
                    break
        
        if not synthetic_csv.exists():
            return None
        
        try:
            with open(synthetic_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get('synthetic_prompt_id') == prompt_id:
                        # Return minimal data needed for visual evaluation
                        return {
                            'synthetic_prompt_id': prompt_id,
                            'synthetic_prompt': row.get('synthetic_prompt', ''),
                            'prompt_scenario': row.get('prompt_scenario', ''),
                            'complexity_level': row.get('complexity_level', ''),
                            'expected_response_criteria': row.get('expected_response_criteria', ''),
                            'context_text': row.get('context_text', ''),
                            # Empty response fields - will be evaluated from screenshots
                            'response_copilot': '',
                            'response_chatgpt': '',
                            'response_gemini': '',
                            'response_time_seconds_copilot': '0',
                            'response_time_seconds_chatgpt': '0',
                            'response_time_seconds_gemini': '0',
                        }
        except Exception as e:
            print(f"Warning: Could not load synthetic prompt data: {e}")
        
        return None


# =============================================================================
# INTEGRATED EVALUATION RUNNER
# =============================================================================

class IntegratedEvaluationRunner:
    """
    Main orchestrator integrating stealth agent with evaluation framework.
    """
    
    def __init__(
        self,
        eval_enabled: bool = True,
        eval_mode: str = "dual",
        chatbots: List[str] = None,
        config: Dict = None
    ):
        self.eval_enabled = eval_enabled
        self.eval_mode = eval_mode
        self.chatbots = chatbots or DEFAULT_CONFIG["chatbots"]
        self.config = config or DEFAULT_CONFIG
        
        # Initialize components
        self.screenshot_manager = ScreenshotManager(self.config["screenshots_dir"])
        self.data_loader = DataLoader(self.config["consolidated_csv"])
        self.progress_manager = EvaluationProgressManager(
            base_dir=self.config["results_dir"],
            progress_subdir="eval_progress"
        )
        self.feature_extractor = VisualFeatureExtractor(self.config["screenshots_dir"])
        self.evaluation_engine = EvaluationEngine(mode=eval_mode)
        self.aggregator = ScoreAggregator()
    
    def check_data_availability(
        self, 
        prompt_id: str, 
        chatbot: str
    ) -> Tuple[bool, bool]:
        """
        Check if data (response + screenshots) is available for evaluation.
        
        Returns:
            Tuple of (has_response, has_screenshots)
        """
        has_response = bool(self.data_loader.get_response(prompt_id, chatbot))
        has_screenshots = self.screenshot_manager.screenshots_exist(prompt_id, chatbot)
        
        return has_response, has_screenshots
    
    def check_data_quality(
        self,
        prompt_id: str,
        chatbot: str
    ) -> Tuple[bool, str]:
        """
        Check if data quality is sufficient for evaluation.
        
        Args:
            prompt_id: The prompt ID
            chatbot: The chatbot name
            
        Returns:
            Tuple of (is_valid, reason)
        """
        response = self.data_loader.get_response(prompt_id, chatbot)
        has_screenshots = self.screenshot_manager.screenshots_exist(prompt_id, chatbot)
        
        # Check response quality
        if not response:
            return False, "no_response"
        
        if len(response) < MIN_VALID_RESPONSE_LENGTH:
            # Check if it's an error response
            error_indicators = ["ERROR", "error", "failed", "timeout", "bot detected"]
            if any(ind.lower() in response.lower() for ind in error_indicators):
                return False, "error_response"
            return False, "short_response"
        
        # Check screenshots
        if not has_screenshots:
            return False, "no_screenshots"
        
        return True, "valid"
    
    def get_prompts_needing_capture(
        self,
        prompt_ids: List[str]
    ) -> Dict[str, List[str]]:
        """
        Check which prompts need data capture for which chatbots.
        
        Returns:
            Dict mapping prompt_id to list of chatbots needing capture
        """
        needs_capture = {}
        
        for prompt_id in prompt_ids:
            chatbots_needing_data = []
            
            for chatbot in self.chatbots:
                is_valid, reason = self.check_data_quality(prompt_id, chatbot)
                
                if not is_valid:
                    chatbots_needing_data.append(chatbot)
                    print(f"  {prompt_id}/{chatbot}: needs capture ({reason})")
            
            if chatbots_needing_data:
                needs_capture[prompt_id] = chatbots_needing_data
        
        return needs_capture
    
    async def run_stealth_agent_for_prompts(
        self,
        prompt_ids: List[str],
        chatbots_per_prompt: Dict[str, List[str]] = None
    ) -> bool:
        """
        Run the stealth agent to capture missing data.
        
        Args:
            prompt_ids: List of prompt IDs to capture
            chatbots_per_prompt: Optional dict mapping prompt_id to chatbots to capture
                                 If None, captures all chatbots for all prompts
        
        Returns:
            True if capture was successful
        """
        if not prompt_ids:
            print("No prompts to capture")
            return True
        
        # Import stealth agent
        try:
            from chatbot_stealth_agent import run_evaluation as run_stealth_capture
        except ImportError:
            print("ERROR: Could not import chatbot_stealth_agent")
            return False
        
        # Determine range
        prompt_nums = []
        for pid in prompt_ids:
            try:
                num = int(pid.replace('SP_', ''))
                prompt_nums.append(num)
            except ValueError:
                continue
        
        if not prompt_nums:
            print("No valid prompt IDs to capture")
            return False
        
        start_id = min(prompt_nums)
        end_id = max(prompt_nums)
        
        # Get input CSV path
        input_csv = self._find_synthetic_prompts_csv()
        if not input_csv:
            print("ERROR: Could not find synthetic prompts CSV")
            return False
        
        print(f"\n{'='*60}")
        print(f"RUNNING STEALTH AGENT FOR MISSING DATA")
        print(f"{'='*60}")
        print(f"Prompts: {len(prompt_ids)} ({start_id} to {end_id})")
        print(f"Input CSV: {input_csv}")
        
        # Run stealth agent
        try:
            await run_stealth_capture(
                input_csv=str(input_csv),
                start_id=start_id,
                end_id=end_id,
                chatbots=self.chatbots
            )
            
            # Reload data after capture
            self.data_loader._data_cache = {}
            self.data_loader.load_data()
            
            return True
            
        except Exception as e:
            print(f"ERROR running stealth agent: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _find_synthetic_prompts_csv(self) -> Optional[Path]:
        """Find the synthetic prompts CSV file."""
        # Try v4 enhanced first
        patterns = [
            "synthetic_prompts/synthetic_prompts_v4_enhanced_20260109_192355.csv",
            "synthetic_prompts/synthetic_prompts_v4_enhanced_*.csv",
            "synthetic_prompts/synthetic_prompts_v3_*.csv",
        ]
        
        for pattern in patterns:
            matches = list(Path(".").glob(pattern))
            if matches:
                return matches[0]
        
        return None
    
    def evaluate_single_response(
        self,
        prompt_id: str,
        chatbot: str,
        prompt_data: Dict
    ) -> ResponseEvaluation:
        """
        Evaluate a single chatbot response.
        
        Args:
            prompt_id: The synthetic prompt ID
            chatbot: The chatbot name
            prompt_data: Full row data from CSV
        
        Returns:
            ResponseEvaluation object
        """
        response_text = prompt_data.get(f'response_{chatbot}', '')
        
        # In visual mode, we can proceed without response text if screenshots exist
        if not response_text and self.eval_mode != "visual":
            return None
        
        # For visual mode, verify screenshots exist
        if self.eval_mode == "visual" and not response_text:
            screenshots = self.screenshot_manager.get_screenshot_paths(prompt_id, chatbot)
            if not screenshots:
                return None
        
        evaluation = ResponseEvaluation(
            prompt_id=prompt_id,
            chatbot=chatbot,
            evaluation_mode=self.eval_mode
        )
        
        # Extract prompt info
        synthetic_prompt = prompt_data.get('synthetic_prompt', '')
        context_text = prompt_data.get('context_text', '')
        expected_criteria = prompt_data.get('expected_response_criteria', '')
        
        # Parse evaluation dimensions from the prompt
        try:
            dimensions = json.loads(prompt_data.get('evaluation_dimensions', '[]'))
        except json.JSONDecodeError:
            dimensions = ["factuality", "helpfulness", "formatting"]
        
        # Map prompt dimensions to our 7 core dimensions
        dimension_mapping = {
            "accuracy": "factuality",
            "clarity": "formatting",
            "strategic_relevance": "helpfulness",
            "conciseness": "formatting",
            "professionalism": "safety"
        }
        
        # Text-based evaluation
        if self.eval_mode in ["text", "dual"]:
            # Generate evaluation prompts for each dimension
            eval_prompts = {}
            for dimension in DIMENSION_WEIGHTS.keys():
                if dimension != "latency":  # Latency is calculated from timing
                    eval_prompts[dimension] = self.evaluation_engine.get_evaluation_prompt(
                        dimension=dimension,
                        prompt=synthetic_prompt,
                        response=response_text,
                        context=context_text,
                        expected_criteria=expected_criteria
                    )
            
            # Store prompts for manual/automated evaluation
            evaluation.text_evaluation = {
                "prompts": eval_prompts,
                "response_text": response_text[:500] + "..." if len(response_text) > 500 else response_text
            }
            
            # For now, use text-based feature extraction to estimate formatting
            text_features = self.feature_extractor.extract_from_text(response_text)
            formatting_score = text_features.get_formatting_score()
            
            # Set estimated scores based on text analysis
            # In production, these would come from LLM evaluation
            evaluation.dimension_scores["formatting"] = DimensionScore.from_raw(
                dimension="formatting",
                raw_score=formatting_score,
                reasoning=f"Text-based analysis: {text_features.header_count} headers, "
                         f"{text_features.bullet_count} bullets, "
                         f"{'has tables' if text_features.has_tables else 'no tables'}",
                confidence=0.7
            )
        
        # Visual evaluation
        if self.eval_mode in ["visual", "dual"]:
            screenshots = self.screenshot_manager.get_screenshot_paths(prompt_id, chatbot)
            
            if screenshots:
                evaluation.visual_evaluation = {
                    "screenshot_count": len(screenshots),
                    "screenshot_paths": screenshots
                }
                
                # Store visual analysis prompt for LLM evaluation
                visual_prompt = self.feature_extractor.get_screenshot_analysis_prompt(
                    prompt=synthetic_prompt,
                    chatbot=chatbot
                )
                evaluation.visual_evaluation["analysis_prompt"] = visual_prompt
        
        # Latency scoring (always included)
        response_time = self.data_loader.get_response_time(prompt_id, chatbot)
        latency_score = calculate_latency_score(response_time)
        evaluation.dimension_scores["latency"] = latency_score
        
        # Calculate UX Overall from available scores
        evaluation.ux_overall = self.evaluation_engine.calculate_ux_overall(
            evaluation.dimension_scores
        )
        
        return evaluation
    
    async def run_evaluation_batch(
        self,
        prompt_ids: List[str],
        force_capture: bool = False,
        auto_capture: bool = True
    ) -> Dict:
        """
        Run evaluation for a batch of prompts.
        
        Args:
            prompt_ids: List of prompt IDs to evaluate
            force_capture: If True, run stealth agent even if data exists
            auto_capture: If True, automatically run stealth agent for missing/invalid data
        
        Returns:
            Summary dict with results
        """
        results = {
            "total": len(prompt_ids),
            "evaluated": 0,
            "skipped": 0,
            "captured": 0,
            "missing_data": [],
            "evaluations": {}
        }
        
        # Initialize progress tracking
        self.progress_manager.initialize_progress(prompt_ids, self.chatbots)
        
        print(f"\n{'='*60}")
        print(f"Starting Evaluation: {len(prompt_ids)} prompts")
        print(f"Mode: {self.eval_mode} | Eval Enabled: {self.eval_enabled}")
        print(f"Auto-capture: {auto_capture}")
        print(f"{'='*60}")
        
        # =================================================================
        # STEP 1: Check data quality and identify prompts needing capture
        # =================================================================
        if auto_capture or force_capture:
            print(f"\n📋 Checking data quality for {len(prompt_ids)} prompts...")
            needs_capture = self.get_prompts_needing_capture(prompt_ids)
            
            if needs_capture or force_capture:
                prompts_to_capture = list(needs_capture.keys()) if needs_capture else prompt_ids
                
                print(f"\n⚠️  {len(prompts_to_capture)} prompts need data capture")
                
                if self.eval_enabled:
                    # Run stealth agent
                    capture_success = await self.run_stealth_agent_for_prompts(prompts_to_capture)
                    
                    if capture_success:
                        results["captured"] = len(prompts_to_capture)
                        print(f"✓ Captured data for {len(prompts_to_capture)} prompts")
                    else:
                        print(f"⚠️  Capture failed for some prompts")
                else:
                    print("   Skipping capture (eval disabled)")
            else:
                print(f"✓ All {len(prompt_ids)} prompts have valid data")
        
        # =================================================================
        # STEP 2: Run evaluation on all prompts
        # =================================================================
        print(f"\n{'='*60}")
        print(f"RUNNING EVALUATIONS")
        print(f"{'='*60}\n")
        
        for prompt_id in prompt_ids:
            prompt_data = self.data_loader.get_prompt_data(prompt_id)
            
            # In visual mode, we can proceed with screenshots even without CSV text
            if not prompt_data and self.eval_mode == "visual":
                # Check if screenshots exist for any chatbot
                has_any_screenshots = any(
                    self.screenshot_manager.get_screenshot_paths(prompt_id, chatbot)
                    for chatbot in self.chatbots
                )
                if has_any_screenshots:
                    # Create minimal prompt_data from synthetic prompts file
                    prompt_data = self.data_loader.get_synthetic_prompt_data(prompt_id)
                    if prompt_data:
                        print(f"📸 {prompt_id}: Visual mode - using screenshots only")
                    
            if not prompt_data:
                print(f"⚠️  {prompt_id}: No data available")
                results["missing_data"].append(prompt_id)
                self.progress_manager.mark_prompt_skipped(prompt_id, "No data available")
                continue
            
            print(f"\n📊 Evaluating {prompt_id}...")
            prompt_results = {}
            
            for chatbot in self.chatbots:
                has_response, has_screenshots = self.check_data_availability(prompt_id, chatbot)
                
                # In visual mode, we only need screenshots
                if self.eval_mode == "visual" and has_screenshots:
                    has_response = True  # Override for visual-only mode
                
                # Check if we need to run stealth agent
                needs_capture = False
                if force_capture:
                    needs_capture = True
                elif not has_response and self.eval_mode != "visual":
                    needs_capture = True
                    print(f"   {chatbot}: No response data - capture needed")
                
                if needs_capture and not self.eval_enabled:
                    print(f"   {chatbot}: Capture needed but eval disabled - skipping")
                    continue
                
                if not has_response and not has_screenshots:
                    self.progress_manager.mark_chatbot_failed(
                        prompt_id, chatbot, "No response or screenshot data"
                    )
                    continue
                
                # Check if already evaluated
                if self.progress_manager.is_chatbot_evaluated(prompt_id, chatbot):
                    print(f"   {chatbot}: Already evaluated - loading from cache")
                    cached = self.progress_manager.load_chatbot_evaluation(prompt_id, chatbot)
                    if cached:
                        prompt_results[chatbot] = cached
                        continue
                
                # Run evaluation
                if self.eval_enabled:
                    try:
                        print(f"   Running evaluation for {chatbot}...")
                        evaluation = self.evaluate_single_response(
                            prompt_id, chatbot, prompt_data
                        )
                        
                        if evaluation:
                            # Save progress
                            self.progress_manager.save_chatbot_evaluation(
                                prompt_id, chatbot, evaluation.to_dict()
                            )
                            prompt_results[chatbot] = evaluation.to_dict()
                            
                            # Add to aggregator
                            self.aggregator.add_evaluation(
                                chatbot=chatbot,
                                dimension_scores={
                                    k: v.raw_score for k, v in evaluation.dimension_scores.items()
                                },
                                ux_overall=evaluation.ux_overall
                            )
                            
                            print(f"   ✓ {chatbot}: Evaluated (UX: {evaluation.ux_overall:.3f})")
                        else:
                            print(f"   ✗ {chatbot}: No evaluation returned")
                    
                    except Exception as e:
                        import traceback
                        print(f"   ✗ {chatbot}: Evaluation failed - {str(e)}")
                        traceback.print_exc()
                        self.progress_manager.mark_chatbot_failed(prompt_id, chatbot, str(e))
            
            if prompt_results:
                results["evaluations"][prompt_id] = prompt_results
                results["evaluated"] += 1
                
                # Save prompt summary
                self.progress_manager.save_prompt_summary(prompt_id, {
                    "chatbot_evaluations": prompt_results,
                    "evaluation_mode": self.eval_mode
                })
            else:
                results["skipped"] += 1
        
        return results
    
    def run_aggregation(self) -> GlobalAggregation:
        """
        Run aggregation on all completed evaluations.
        
        Returns:
            GlobalAggregation object
        """
        file_aggregator = FileBasedAggregator(
            progress_dir=str(self.progress_manager.progress_dir),
            output_dir=self.config["results_dir"]
        )
        
        count = file_aggregator.load_evaluations()
        print(f"\nLoaded {count} evaluations for aggregation")
        
        # Generate and save aggregation
        global_agg = file_aggregator.generate_aggregation()
        output_path = file_aggregator.save_aggregation()
        
        # Print summary
        file_aggregator.print_summary()
        
        return global_agg


# =============================================================================
# CLI INTERFACE
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Integrated Chatbot Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Run evaluation for prompts 100-110:
    python run_integrated_evaluation.py --start 100 --end 110 --eval True
    
  Run capture only (no evaluation):
    python run_integrated_evaluation.py --start 100 --end 110 --eval False
    
  Evaluate existing data only:
    python run_integrated_evaluation.py --eval-only --start 100 --end 110
    
  Aggregate all results:
    python run_integrated_evaluation.py --aggregate-only
        """
    )
    
    parser.add_argument(
        "--start", type=int,
        help="Starting prompt ID number (e.g., 100 for SP_000100)"
    )
    parser.add_argument(
        "--end", type=int,
        help="Ending prompt ID number (e.g., 110 for SP_000110)"
    )
    parser.add_argument(
        "--eval", type=str, default="True",
        choices=["True", "False", "true", "false"],
        help="Enable/disable evaluation (default: True)"
    )
    parser.add_argument(
        "--mode", type=str, default="dual",
        choices=["text", "visual", "dual"],
        help="Evaluation mode (default: dual)"
    )
    parser.add_argument(
        "--chatbots", type=str, default="copilot,chatgpt,gemini",
        help="Comma-separated list of chatbots to evaluate"
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Run evaluation only on existing data (no stealth agent)"
    )
    parser.add_argument(
        "--aggregate-only", action="store_true",
        help="Run aggregation only on completed evaluations"
    )
    parser.add_argument(
        "--force-capture", action="store_true",
        help="Force re-capture even if data exists"
    )
    parser.add_argument(
        "--no-auto-capture", action="store_true",
        help="Disable automatic capture of missing data"
    )
    parser.add_argument(
        "--progress", action="store_true",
        help="Show evaluation progress summary"
    )
    
    return parser.parse_args()


async def main():
    """Main entry point."""
    args = parse_args()
    
    # Parse eval flag
    eval_enabled = args.eval.lower() == "true"
    
    # Parse chatbots
    chatbots = [cb.strip().lower() for cb in args.chatbots.split(",")]
    
    # Auto-capture is enabled by default unless --no-auto-capture or --eval-only
    auto_capture = not (args.no_auto_capture or args.eval_only)
    
    # Initialize runner
    runner = IntegratedEvaluationRunner(
        eval_enabled=eval_enabled,
        eval_mode=args.mode,
        chatbots=chatbots
    )
    
    # Handle special modes
    if args.progress:
        runner.progress_manager.print_progress()
        return
    
    if args.aggregate_only:
        print("Running aggregation only...")
        runner.run_aggregation()
        return
    
    # Determine prompt range
    if args.start is not None and args.end is not None:
        # Generate IDs for the range - we'll check data quality later
        prompt_ids = [f"SP_{i:06d}" for i in range(args.start, args.end + 1)]
        
        # Also check if any are already in CSV
        csv_ids = runner.data_loader.get_prompt_ids_in_range(args.start, args.end)
        if csv_ids:
            print(f"Found {len(csv_ids)} prompts already in CSV")
        
        if args.mode == "visual" and args.no_auto_capture:
            # Filter to prompts that have screenshots (for visual-only mode without capture)
            available_screenshots = runner.screenshot_manager.get_prompts_with_screenshots()
            visual_prompt_ids = [
                pid for pid in prompt_ids 
                if pid in available_screenshots
            ]
            if visual_prompt_ids:
                prompt_ids = visual_prompt_ids
                print(f"Visual mode: Found {len(prompt_ids)} prompts with screenshots")
    else:
        # Use all prompts with screenshots
        prompt_ids = runner.screenshot_manager.get_prompts_with_screenshots()
        
        if not prompt_ids:
            print("No prompt IDs specified and no screenshots found.")
            print("Use --start and --end to specify a range, or run the stealth agent first.")
            return
    
    print(f"Prompt IDs to evaluate: {len(prompt_ids)}")
    print(f"Range: {prompt_ids[0]} to {prompt_ids[-1]}")
    
    # Run evaluation
    results = await runner.run_evaluation_batch(
        prompt_ids=prompt_ids,
        force_capture=args.force_capture,
        auto_capture=auto_capture
    )
    
    # Print summary
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETE")
    print(f"{'='*60}")
    print(f"Total prompts: {results['total']}")
    print(f"Captured: {results.get('captured', 0)}")
    print(f"Evaluated: {results['evaluated']}")
    print(f"Skipped: {results['skipped']}")
    if results['missing_data']:
        print(f"Missing data: {len(results['missing_data'])} prompts")
    
    # Run aggregation if we evaluated anything
    if results['evaluated'] > 0:
        print("\nRunning aggregation...")
        runner.run_aggregation()
    
    # Show final progress
    runner.progress_manager.print_progress()


if __name__ == "__main__":
    asyncio.run(main())
