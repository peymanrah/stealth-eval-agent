"""
=============================================================================
UNIFIED EVALUATION RUNNER
=============================================================================
Main entry point for running the complete evaluation pipeline.

This script orchestrates:
1. STEALTH CAPTURE: Run stealth agent to capture chatbot responses & screenshots
2. TEXT EVALUATION: Run LLM-as-Judge evaluation on response text
3. VISUAL EVALUATION: Generate templates for visual evaluation (manual/chat-based)
4. COMBINE RESULTS: Merge text and visual evaluations into final scores

Usage:
    # Full pipeline
    python run_evaluation.py --all --prompts 1:10

    # Individual stages
    python run_evaluation.py --stealth --prompts 1:10          # Capture only
    python run_evaluation.py --text-eval --prompts 1:10        # Text evaluation only
    python run_evaluation.py --visual-prep --prompts 1:10      # Prepare visual eval
    python run_evaluation.py --combine --prompts 1:10          # Combine results

    # Advanced options
    python run_evaluation.py --stealth --chatbots copilot,gemini --prompts 1:5
    python run_evaluation.py --text-eval --dimensions factuality,helpfulness
    python run_evaluation.py --status                          # Show pipeline status

Author: Evaluation Framework Team
Date: January 2026
=============================================================================
"""

import os
import sys
import csv
import json
import asyncio
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

# =============================================================================
# CONFIGURATION
# =============================================================================

# Default paths
SYNTHETIC_PROMPTS_DIR = Path("synthetic_prompts")
EVALUATION_RESULTS_DIR = Path("evaluation_results")
SCREENSHOTS_DIR = EVALUATION_RESULTS_DIR / "screenshots"
CONFIG_FILE = Path("config.json")

# Default chatbots
DEFAULT_CHATBOTS = ["copilot", "chatgpt", "gemini"]

# File patterns
CONSOLIDATED_CSV = EVALUATION_RESULTS_DIR / "evaluation_consolidated.csv"
TEXT_EVAL_PATTERN = "text_evaluation_*.json"
VISUAL_EVAL_PATTERN = "visual_evaluation_*.json"
COMBINED_RESULTS = EVALUATION_RESULTS_DIR / "evaluation_final.json"


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def load_config() -> Dict:
    """Load configuration from config.json."""
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE) as f:
            return json.load(f)
    return {}


def find_latest_v4_file() -> Optional[Path]:
    """Find the latest V4 synthetic prompts file."""
    v4_files = list(SYNTHETIC_PROMPTS_DIR.glob("synthetic_prompts_v4_enhanced_*.csv"))
    if v4_files:
        return max(v4_files, key=lambda p: p.stat().st_mtime)
    return None


def parse_prompt_range(range_str: str) -> Tuple[int, int]:
    """
    Parse prompt range string.
    
    Formats supported:
    - '1:10' -> prompts 1 to 10
    - '100:110' -> prompts 100 to 110
    - '5' -> just prompt 5
    - 'SP_000005' -> specific prompt ID
    
    Returns:
        Tuple of (start_id, end_id)
    """
    if range_str.startswith("SP_"):
        # Specific prompt ID
        num = int(range_str.replace("SP_", ""))
        return num, num
    
    if ':' in range_str:
        parts = range_str.split(':')
        return int(parts[0]), int(parts[1])
    
    # Single number
    num = int(range_str)
    return num, num


def get_prompt_id(num: int) -> str:
    """Convert prompt number to ID format."""
    return f"SP_{num:06d}"


def get_pipeline_status() -> Dict:
    """
    Get current status of the evaluation pipeline.
    
    Returns dict with status for each stage.
    """
    status = {
        "synthetic_prompts": {
            "exists": False,
            "file": None,
            "count": 0
        },
        "stealth_capture": {
            "completed": False,
            "prompts_captured": 0,
            "chatbots": []
        },
        "text_evaluation": {
            "completed": False,
            "prompts_evaluated": 0,
            "latest_file": None
        },
        "visual_evaluation": {
            "prepared": False,
            "screenshots_count": 0
        },
        "combined_results": {
            "exists": False,
            "file": None
        }
    }
    
    # Check synthetic prompts
    v4_file = find_latest_v4_file()
    if v4_file:
        status["synthetic_prompts"]["exists"] = True
        status["synthetic_prompts"]["file"] = str(v4_file)
        try:
            with open(v4_file, encoding='utf-8') as f:
                reader = csv.reader(f)
                status["synthetic_prompts"]["count"] = sum(1 for _ in reader) - 1
        except Exception as e:
            status["synthetic_prompts"]["count"] = 0
    
    # Check stealth capture
    if CONSOLIDATED_CSV.exists():
        try:
            with open(CONSOLIDATED_CSV, encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            status["stealth_capture"]["prompts_captured"] = len(rows)
            
            # Check which chatbots have responses
            chatbots_found = set()
            for row in rows:
                for cb in DEFAULT_CHATBOTS:
                    if row.get(f"response_{cb}") and not row.get(f"response_{cb}").startswith("ERROR"):
                        chatbots_found.add(cb)
            
            status["stealth_capture"]["chatbots"] = list(chatbots_found)
            status["stealth_capture"]["completed"] = len(rows) > 0
        except Exception as e:
            status["stealth_capture"]["prompts_captured"] = 0
    
    # Check text evaluation
    text_files = list(EVALUATION_RESULTS_DIR.glob(TEXT_EVAL_PATTERN))
    if text_files:
        latest = max(text_files, key=lambda p: p.stat().st_mtime)
        status["text_evaluation"]["latest_file"] = str(latest)
        with open(latest) as f:
            data = json.load(f)
            status["text_evaluation"]["prompts_evaluated"] = len(data)
        status["text_evaluation"]["completed"] = True
    
    # Check visual evaluation prep
    if SCREENSHOTS_DIR.exists():
        prompt_dirs = [d for d in SCREENSHOTS_DIR.iterdir() if d.is_dir()]
        total_screenshots = sum(
            len(list(d.rglob("*.png"))) for d in prompt_dirs
        )
        status["visual_evaluation"]["screenshots_count"] = total_screenshots
        status["visual_evaluation"]["prepared"] = total_screenshots > 0
    
    # Check combined results
    if COMBINED_RESULTS.exists():
        status["combined_results"]["exists"] = True
        status["combined_results"]["file"] = str(COMBINED_RESULTS)
    
    return status


def print_status():
    """Print formatted pipeline status."""
    status = get_pipeline_status()
    
    print("\n" + "=" * 70)
    print("EVALUATION PIPELINE STATUS")
    print("=" * 70)
    
    # Synthetic prompts
    sp = status["synthetic_prompts"]
    icon = "✓" if sp["exists"] else "✗"
    print(f"\n{icon} Synthetic Prompts")
    if sp["exists"]:
        print(f"    File: {sp['file']}")
        print(f"    Count: {sp['count']} prompts")
    else:
        print("    Not found - run prompt generation first")
    
    # Stealth capture
    sc = status["stealth_capture"]
    icon = "✓" if sc["completed"] else "✗"
    print(f"\n{icon} Stealth Capture")
    if sc["completed"]:
        print(f"    Prompts captured: {sc['prompts_captured']}")
        print(f"    Chatbots: {', '.join(sc['chatbots'])}")
    else:
        print("    Not yet run")
    
    # Text evaluation
    te = status["text_evaluation"]
    icon = "✓" if te["completed"] else "✗"
    print(f"\n{icon} Text Evaluation")
    if te["completed"]:
        print(f"    Prompts evaluated: {te['prompts_evaluated']}")
        print(f"    Latest: {te['latest_file']}")
    else:
        print("    Not yet run")
    
    # Visual evaluation
    ve = status["visual_evaluation"]
    icon = "✓" if ve["prepared"] else "✗"
    print(f"\n{icon} Visual Evaluation Prep")
    if ve["prepared"]:
        print(f"    Screenshots: {ve['screenshots_count']}")
    else:
        print("    No screenshots captured yet")
    
    # Combined results
    cr = status["combined_results"]
    icon = "✓" if cr["exists"] else "✗"
    print(f"\n{icon} Combined Results")
    if cr["exists"]:
        print(f"    File: {cr['file']}")
    else:
        print("    Not yet generated")
    
    print("\n" + "=" * 70)


# =============================================================================
# STAGE RUNNERS
# =============================================================================

async def run_stealth_capture(
    start_id: int,
    end_id: int,
    chatbots: List[str] = None,
    max_retries: int = 3
) -> bool:
    """
    Run stealth agent to capture chatbot responses.
    
    This imports and runs the stealth agent from chatbot_stealth_agent.py.
    """
    print("\n" + "=" * 70)
    print("STAGE 1: STEALTH CAPTURE")
    print("=" * 70)
    
    # Import stealth agent
    try:
        from chatbot_stealth_agent import run_evaluation
    except ImportError as e:
        print(f"ERROR: Could not import stealth agent: {e}")
        return False
    
    # Find input file
    input_file = find_latest_v4_file()
    if not input_file:
        print("ERROR: No V4 synthetic prompts file found!")
        return False
    
    print(f"Input file: {input_file}")
    print(f"Prompt range: {start_id} to {end_id}")
    print(f"Chatbots: {chatbots or DEFAULT_CHATBOTS}")
    
    # Run stealth capture
    try:
        await run_evaluation(
            str(input_file),
            limit=end_id,  # Used if range not specified
            chatbots=chatbots or DEFAULT_CHATBOTS,
            max_retries=max_retries,
            start_id=start_id,
            end_id=end_id
        )
        print("\n✓ Stealth capture complete!")
        return True
    except Exception as e:
        print(f"\n✗ Stealth capture failed: {e}")
        return False


def run_text_evaluation(
    start_id: int,
    end_id: int,
    chatbots: List[str] = None,
    dimensions: List[str] = None,
    dry_run: bool = False
) -> bool:
    """
    Run agent-based text evaluation (LLM-as-Judge).
    
    NO API KEY NEEDED - The VS Code Claude agent evaluates directly in chat.
    
    This generates evaluation prompts and guidance for the agent to evaluate.
    """
    print("\n" + "=" * 70)
    print("STAGE 2: TEXT EVALUATION (Agent-Based)")
    print("=" * 70)
    
    # Import text evaluator
    try:
        from text_evaluator import AgentEvaluationGenerator, print_batch_summary
    except ImportError as e:
        print(f"ERROR: Could not import text evaluator: {e}")
        return False
    
    print(f"Prompt range: {start_id} to {end_id}")
    print(f"Chatbots: {chatbots or DEFAULT_CHATBOTS}")
    print("\n📋 NO API KEY NEEDED - Agent evaluates directly in VS Code chat!")
    
    try:
        generator = AgentEvaluationGenerator()
        batch = generator.generate_evaluation_batch(
            start_id=start_id,
            end_id=end_id,
            chatbots=chatbots,
            dimensions=dimensions
        )
        
        if dry_run:
            print_batch_summary(batch)
            print("\n💡 To evaluate:")
            print("   1. Run: python text_evaluator.py --show SP_000001 copilot factuality")
            print("   2. Agent evaluates and provides JSON response")
            print("   3. Or generate batch: python text_evaluator.py --generate --prompts 1:10")
            return True
        
        # Save evaluation batch for agent
        output_path = generator.save_batch(batch)
        
        print(f"\n✓ Evaluation batch prepared!")
        print(f"   File: {output_path}")
        print(f"\n📋 Next steps for agent-based evaluation:")
        print(f"   1. Use: python text_evaluator.py --show <prompt_id> <chatbot> <dimension>")
        print(f"      to display evaluation prompts")
        print(f"   2. Agent (Claude) evaluates directly in chat")
        print(f"   3. After collecting results, run:")
        print(f"      python text_evaluator.py --process-results <results_file>")
        return True
        
    except Exception as e:
        print(f"\n✗ Text evaluation preparation failed: {e}")
        return False


def run_visual_preparation(
    start_id: int,
    end_id: int,
    chatbots: List[str] = None
) -> bool:
    """
    Prepare visual evaluation templates.
    
    Creates a JSON file with screenshot paths organized by prompt and chatbot
    for use in visual evaluation workflow.
    """
    print("\n" + "=" * 70)
    print("STAGE 3: VISUAL EVALUATION PREPARATION")
    print("=" * 70)
    
    if not SCREENSHOTS_DIR.exists():
        print("ERROR: Screenshots directory not found!")
        print("Run stealth capture first.")
        return False
    
    chatbots = chatbots or DEFAULT_CHATBOTS
    visual_prep = []
    
    for num in range(start_id, end_id + 1):
        prompt_id = get_prompt_id(num)
        prompt_dir = SCREENSHOTS_DIR / prompt_id
        
        if not prompt_dir.exists():
            continue
        
        prompt_entry = {
            "prompt_id": prompt_id,
            "chatbots": {}
        }
        
        for chatbot in chatbots:
            chatbot_dir = prompt_dir / chatbot
            if chatbot_dir.exists():
                screenshots = sorted(chatbot_dir.glob("*.png"))
                prompt_entry["chatbots"][chatbot] = {
                    "screenshot_count": len(screenshots),
                    "screenshots": [str(s) for s in screenshots],
                    "visual_scores": {
                        "first_screen_impact": None,
                        "format_content_match": None,
                        "visual_consistency": None,
                        "information_hierarchy": None,
                        "composite_score": None,
                        "evaluator_notes": ""
                    }
                }
        
        if prompt_entry["chatbots"]:
            visual_prep.append(prompt_entry)
    
    if not visual_prep:
        print("No screenshots found for the specified prompt range.")
        return False
    
    # Save visual evaluation template
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    template_path = EVALUATION_RESULTS_DIR / f"visual_evaluation_template_{timestamp}.json"
    
    with open(template_path, 'w') as f:
        json.dump({
            "created": datetime.now().isoformat(),
            "prompt_range": f"{start_id}:{end_id}",
            "chatbots": chatbots,
            "instructions": """
Visual Evaluation Instructions:
1. Open each screenshot and evaluate on 4 dimensions (1-5 scale):
   - First Screen Impact (30%): Key info visible without scrolling
   - Format-Content Match (30%): Appropriate use of tables, lists, etc.
   - Visual Consistency (25%): Consistent formatting throughout
   - Information Hierarchy (15%): Important info visually prominent

2. Fill in scores for each chatbot per prompt
3. Save this file and run: python run_evaluation.py --combine

Note: For automated visual evaluation, attach screenshots to Claude chat
and use the evaluation rubric from Enhanced_Visual_Evaluation_Rubric.md
            """,
            "prompts": visual_prep
        }, f, indent=2)
    
    print(f"\n✓ Visual evaluation template created!")
    print(f"  File: {template_path}")
    print(f"  Prompts: {len(visual_prep)}")
    print(f"\n📋 Next steps:")
    print(f"  1. Open the template file")
    print(f"  2. Evaluate screenshots for each prompt/chatbot")
    print(f"  3. Fill in visual_scores for each entry")
    print(f"  4. Run: python run_evaluation.py --combine")
    
    return True


def run_combine_results(
    start_id: int = None,
    end_id: int = None
) -> bool:
    """
    Combine text and visual evaluation results.
    
    Merges the latest text evaluation results with visual evaluation
    (if available) to produce final scores.
    """
    print("\n" + "=" * 70)
    print("STAGE 4: COMBINE RESULTS")
    print("=" * 70)
    
    # Find latest text evaluation
    text_files = sorted(EVALUATION_RESULTS_DIR.glob(TEXT_EVAL_PATTERN))
    if not text_files:
        print("ERROR: No text evaluation results found!")
        print("Run text evaluation first.")
        return False
    
    latest_text = text_files[-1]
    print(f"Text evaluation: {latest_text}")
    
    with open(latest_text) as f:
        text_results = json.load(f)
    
    # Find visual evaluation (if exists)
    visual_files = sorted(EVALUATION_RESULTS_DIR.glob("visual_evaluation_template_*.json"))
    visual_results = None
    if visual_files:
        latest_visual = visual_files[-1]
        print(f"Visual evaluation: {latest_visual}")
        with open(latest_visual) as f:
            visual_data = json.load(f)
            visual_results = {p["prompt_id"]: p for p in visual_data.get("prompts", [])}
    else:
        print("Visual evaluation: Not found (text scores only)")
    
    # Combine results
    combined = []
    
    for text_result in text_results:
        prompt_id = text_result.get("prompt_id")
        
        entry = {
            "prompt_id": prompt_id,
            "synthetic_prompt": text_result.get("synthetic_prompt"),
            "text_evaluations": text_result.get("evaluations", {}),
            "visual_evaluations": {},
            "combined_scores": {},
            "winner_by_dimension": text_result.get("winner_by_dimension", {}),
            "overall_winner": text_result.get("overall_winner", ""),
            "timestamp": datetime.now().isoformat()
        }
        
        # Add visual scores if available
        if visual_results and prompt_id in visual_results:
            visual_data = visual_results[prompt_id]
            for chatbot, scores in visual_data.get("chatbots", {}).items():
                visual_scores = scores.get("visual_scores", {})
                if visual_scores.get("composite_score") is not None:
                    entry["visual_evaluations"][chatbot] = visual_scores
        
        # Calculate combined scores per chatbot
        for chatbot, text_eval in entry["text_evaluations"].items():
            dim_scores = text_eval.get("dimension_scores", {})
            
            # Use visual score if available, otherwise use formatting from text
            visual_score = None
            if chatbot in entry["visual_evaluations"]:
                visual_score = entry["visual_evaluations"][chatbot].get("composite_score")
            
            # Combine into final UX score
            entry["combined_scores"][chatbot] = {
                "ux_overall": text_eval.get("ux_overall", 0),
                "has_visual_eval": visual_score is not None,
                "dimension_scores": {
                    dim: score.get("raw_score", 0) if isinstance(score, dict) else 0
                    for dim, score in dim_scores.items()
                }
            }
        
        combined.append(entry)
    
    # Determine overall winners
    winner_counts = {}
    for entry in combined:
        winner = entry.get("overall_winner")
        if winner:
            winner_counts[winner] = winner_counts.get(winner, 0) + 1
    
    # Save combined results
    output = {
        "created": datetime.now().isoformat(),
        "summary": {
            "total_prompts": len(combined),
            "has_visual_eval": sum(1 for e in combined if e.get("visual_evaluations")),
            "winner_distribution": winner_counts
        },
        "results": combined
    }
    
    with open(COMBINED_RESULTS, 'w') as f:
        json.dump(output, f, indent=2)
    
    print(f"\n✓ Combined results saved to: {COMBINED_RESULTS}")
    print(f"\n--- Summary ---")
    print(f"Total prompts: {len(combined)}")
    print(f"With visual evaluation: {output['summary']['has_visual_eval']}")
    print(f"\nWinner distribution:")
    for chatbot, count in sorted(winner_counts.items(), key=lambda x: -x[1]):
        pct = count / len(combined) * 100 if combined else 0
        print(f"  {chatbot}: {count} wins ({pct:.1f}%)")
    
    return True


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Unified Evaluation Pipeline Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
PIPELINE STAGES:
  --stealth      Stage 1: Capture chatbot responses using stealth browser
  --text-eval    Stage 2: Run LLM-as-Judge text evaluation
  --visual-prep  Stage 3: Prepare visual evaluation templates
  --combine      Stage 4: Combine text and visual results

EXAMPLES:
  # Check pipeline status
  python run_evaluation.py --status

  # Run full pipeline for prompts 1-10
  python run_evaluation.py --all --prompts 1:10

  # Run individual stages
  python run_evaluation.py --stealth --prompts 1:10
  python run_evaluation.py --text-eval --prompts 1:10
  python run_evaluation.py --visual-prep --prompts 1:10
  python run_evaluation.py --combine

  # With specific chatbots
  python run_evaluation.py --stealth --prompts 1:5 --chatbots copilot,gemini

  # Dry run (no API calls)
  python run_evaluation.py --text-eval --prompts 1:10 --dry-run

PROMPT RANGE FORMAT:
  --prompts 1:10      Prompts SP_000001 to SP_000010
  --prompts 100:110   Prompts SP_000100 to SP_000110
  --prompts 5         Just prompt SP_000005
        """
    )
    
    # Stage selection
    stage_group = parser.add_argument_group('Pipeline Stages')
    stage_group.add_argument('--all', action='store_true', help='Run all stages')
    stage_group.add_argument('--stealth', action='store_true', help='Stage 1: Stealth capture')
    stage_group.add_argument('--text-eval', action='store_true', help='Stage 2: Text evaluation')
    stage_group.add_argument('--visual-prep', action='store_true', help='Stage 3: Visual eval preparation')
    stage_group.add_argument('--combine', action='store_true', help='Stage 4: Combine results')
    stage_group.add_argument('--status', action='store_true', help='Show pipeline status')
    
    # Prompt selection
    prompt_group = parser.add_argument_group('Prompt Selection')
    prompt_group.add_argument('--prompts', '-p', type=str, help='Prompt range (e.g., 1:10, 100:110)')
    prompt_group.add_argument('--prompt', type=str, help='Specific prompt ID (e.g., SP_000005)')
    
    # Options
    options_group = parser.add_argument_group('Options')
    options_group.add_argument('--chatbots', '-c', type=str, help='Comma-separated chatbot list')
    options_group.add_argument('--dimensions', '-d', type=str, help='Comma-separated dimension list')
    options_group.add_argument('--max-retries', type=int, default=3, help='Max retries for stealth capture')
    options_group.add_argument('--dry-run', action='store_true', help='Show what would be done')
    options_group.add_argument('--headless', action='store_true', help='Run browser in headless mode')
    
    args = parser.parse_args()
    
    # Show status
    if args.status:
        print_status()
        return 0
    
    # Check if any stage selected
    if not any([args.all, args.stealth, args.text_eval, args.visual_prep, args.combine]):
        parser.print_help()
        return 1
    
    # Parse prompt range
    start_id, end_id = 1, 10  # Default
    if args.prompts:
        start_id, end_id = parse_prompt_range(args.prompts)
    elif args.prompt:
        if args.prompt.startswith("SP_"):
            num = int(args.prompt.replace("SP_", ""))
        else:
            num = int(args.prompt)
        start_id, end_id = num, num
    
    # Parse chatbots
    chatbots = None
    if args.chatbots:
        chatbots = [cb.strip().lower() for cb in args.chatbots.split(',')]
    
    # Parse dimensions
    dimensions = None
    if args.dimensions:
        dimensions = [d.strip().lower() for d in args.dimensions.split(',')]
    
    print("\n" + "=" * 70)
    print("UNIFIED EVALUATION PIPELINE")
    print("=" * 70)
    print(f"Prompt range: {get_prompt_id(start_id)} to {get_prompt_id(end_id)}")
    print(f"Chatbots: {chatbots or DEFAULT_CHATBOTS}")
    
    success = True
    
    # Run selected stages
    if args.all or args.stealth:
        if args.dry_run:
            print("\n[DRY RUN] Would run stealth capture")
        else:
            success = asyncio.run(run_stealth_capture(
                start_id, end_id, chatbots, args.max_retries
            )) and success
    
    if args.all or args.text_eval:
        success = run_text_evaluation(
            start_id, end_id, chatbots, dimensions, args.dry_run
        ) and success
    
    if args.all or args.visual_prep:
        if args.dry_run:
            print("\n[DRY RUN] Would prepare visual evaluation")
        else:
            success = run_visual_preparation(start_id, end_id, chatbots) and success
    
    if args.all or args.combine:
        if args.dry_run:
            print("\n[DRY RUN] Would combine results")
        else:
            success = run_combine_results(start_id, end_id) and success
    
    # Final status
    print("\n" + "=" * 70)
    if success:
        print("✓ Pipeline completed successfully!")
    else:
        print("✗ Pipeline completed with errors")
    print("=" * 70)
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
