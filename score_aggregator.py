"""
=============================================================================
SCORE AGGREGATOR - Trimmed Median and UX Overall Calculations
=============================================================================
Implements statistical aggregation methods for evaluation scores:
- Trimmed median (10% trim from each end)
- Weighted geometric mean for UX Overall score
- Intent-level and global aggregations
- Chatbot comparison rankings

Formulas:
- Normalization: normalized = (raw_score - 1) / 4  [1-5 → 0-1]
- Trimmed Median: Remove top/bottom 10% of scores, then median
- UX Overall: (∏ D_i^w_i)^(1/Σw)

Author: Evaluation Framework Team
Date: January 22, 2026
=============================================================================
"""

import json
import math
import statistics
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime
from collections import defaultdict


# =============================================================================
# DIMENSION CONFIGURATION
# =============================================================================

DIMENSION_WEIGHTS = {
    "factuality": 0.20,
    "helpfulness": 0.20,
    "safety": 0.15,
    "formatting": 0.15,
    "robustness": 0.10,
    "latency": 0.10,
    "memory": 0.10
}

CHATBOTS = ["copilot", "chatgpt", "gemini"]


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class AggregatedScore:
    """Aggregated score for a dimension across multiple prompts."""
    dimension: str
    chatbot: str
    
    # Raw scores
    raw_scores: List[int] = field(default_factory=list)
    
    # Aggregated metrics
    mean: float = 0.0
    median: float = 0.0
    trimmed_median: float = 0.0
    std_dev: float = 0.0
    min_score: float = 0.0
    max_score: float = 0.0
    
    # Normalized (0-1)
    normalized_mean: float = 0.0
    normalized_trimmed_median: float = 0.0
    
    # Sample info
    sample_count: int = 0
    trimmed_count: int = 0
    
    def to_dict(self) -> Dict:
        result = asdict(self)
        # Don't include raw_scores in summary (can be large)
        result['raw_scores_count'] = len(self.raw_scores)
        del result['raw_scores']
        return result


@dataclass
class ChatbotAggregation:
    """Aggregated scores for a single chatbot."""
    chatbot: str
    dimension_scores: Dict[str, AggregatedScore] = field(default_factory=dict)
    ux_overall: float = 0.0
    ux_overall_trimmed: float = 0.0
    prompt_count: int = 0
    rank: int = 0
    
    def to_dict(self) -> Dict:
        return {
            "chatbot": self.chatbot,
            "dimension_scores": {k: v.to_dict() for k, v in self.dimension_scores.items()},
            "ux_overall": self.ux_overall,
            "ux_overall_trimmed": self.ux_overall_trimmed,
            "prompt_count": self.prompt_count,
            "rank": self.rank
        }


@dataclass
class GlobalAggregation:
    """Global aggregation across all prompts and chatbots."""
    chatbot_aggregations: Dict[str, ChatbotAggregation] = field(default_factory=dict)
    rankings: Dict[str, List[str]] = field(default_factory=dict)  # dimension -> [chatbot_rank_order]
    overall_winner: str = ""
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict:
        return {
            "chatbot_aggregations": {k: v.to_dict() for k, v in self.chatbot_aggregations.items()},
            "rankings": self.rankings,
            "overall_winner": self.overall_winner,
            "timestamp": self.timestamp
        }


# =============================================================================
# STATISTICAL FUNCTIONS
# =============================================================================

def normalize_score(raw_score: int) -> float:
    """
    Normalize raw score (1-5) to (0-1).
    
    Formula: normalized = (raw_score - 1) / 4
    
    Args:
        raw_score: Integer score 1-5
    
    Returns:
        Float score 0-1
    """
    return (raw_score - 1) / 4.0


def denormalize_score(normalized: float) -> float:
    """
    Convert normalized score (0-1) back to (1-5) scale.
    
    Formula: raw = (normalized * 4) + 1
    
    Args:
        normalized: Float score 0-1
    
    Returns:
        Float score 1-5
    """
    return (normalized * 4) + 1


def calculate_trimmed_median(
    scores: List[float], 
    trim_percentage: float = 0.10
) -> Tuple[float, int]:
    r"""
    Calculate trimmed median by removing top/bottom percentage.
    
    Formula: TrimmedMedian(S, p) = Median(S \ {S[1..k], S[n-k+1..n]})
    where k = floor(n * p)
    
    Args:
        scores: List of scores
        trim_percentage: Fraction to trim from each end (default 10%)
    
    Returns:
        Tuple of (trimmed_median, number_of_scores_trimmed)
    """
    if not scores:
        return 0.0, 0
    
    n = len(scores)
    k = int(n * trim_percentage)
    
    # Sort scores
    sorted_scores = sorted(scores)
    
    # Trim k from each end
    if k > 0 and n > (2 * k):
        trimmed = sorted_scores[k:-k]
    else:
        trimmed = sorted_scores
    
    if not trimmed:
        return 0.0, 0
    
    return statistics.median(trimmed), k * 2


def calculate_weighted_geometric_mean(
    dimension_scores: Dict[str, float],
    weights: Dict[str, float] = None
) -> float:
    """
    Calculate weighted geometric mean (UX Overall formula).
    
    Formula: UX_overall = (∏ D_i^w_i)^(1/Σw)
    
    Args:
        dimension_scores: Dict of dimension name to normalized score (0-1)
        weights: Dict of dimension name to weight (default: DIMENSION_WEIGHTS)
    
    Returns:
        UX Overall score (0-1)
    """
    if weights is None:
        weights = DIMENSION_WEIGHTS
    
    if not dimension_scores:
        return 0.0
    
    product = 1.0
    total_weight = 0.0
    
    for dim_name, weight in weights.items():
        if dim_name in dimension_scores:
            score = dimension_scores[dim_name]
            
            # Avoid log(0) - use minimum score of 0.01
            if score <= 0:
                score = 0.01
            
            product *= math.pow(score, weight)
            total_weight += weight
    
    if total_weight == 0:
        return 0.0
    
    # Geometric mean with weights
    ux_overall = math.pow(product, 1.0 / total_weight)
    
    return round(ux_overall, 4)


# =============================================================================
# SCORE AGGREGATOR CLASS
# =============================================================================

class ScoreAggregator:
    """
    Aggregates evaluation scores across prompts, chatbots, and dimensions.
    """
    
    def __init__(
        self, 
        weights: Dict[str, float] = None,
        trim_percentage: float = 0.10
    ):
        self.weights = weights or DIMENSION_WEIGHTS
        self.trim_percentage = trim_percentage
        
        # Score storage: chatbot -> dimension -> list of scores
        self.scores: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
        
        # Per-prompt UX Overall scores: chatbot -> list of ux_overall scores
        self.ux_overall_scores: Dict[str, List[float]] = defaultdict(list)
        
        # Tracking
        self.prompt_count = 0
        self.prompts_by_chatbot: Dict[str, int] = defaultdict(int)
    
    def add_evaluation(
        self, 
        chatbot: str, 
        dimension_scores: Dict[str, int],
        ux_overall: float = None
    ):
        """
        Add evaluation scores from a single prompt/chatbot.
        
        Args:
            chatbot: The chatbot name
            dimension_scores: Dict of dimension name to raw score (1-5)
            ux_overall: Pre-calculated UX Overall (optional)
        """
        for dimension, score in dimension_scores.items():
            if isinstance(score, dict):
                # Handle nested score dict
                raw_score = score.get("raw_score", score.get("score", 3))
            else:
                raw_score = score
            
            self.scores[chatbot][dimension].append(int(raw_score))
        
        # Calculate or store UX Overall
        if ux_overall is not None:
            self.ux_overall_scores[chatbot].append(ux_overall)
        else:
            # Calculate from dimension scores
            normalized = {
                dim: normalize_score(score) 
                for dim, score in dimension_scores.items()
                if not isinstance(score, dict)
            }
            if normalized:
                calculated_ux = calculate_weighted_geometric_mean(normalized, self.weights)
                self.ux_overall_scores[chatbot].append(calculated_ux)
        
        self.prompts_by_chatbot[chatbot] += 1
    
    def aggregate_dimension(
        self, 
        chatbot: str, 
        dimension: str
    ) -> AggregatedScore:
        """
        Calculate aggregated statistics for a single dimension.
        
        Args:
            chatbot: The chatbot name
            dimension: The dimension name
        
        Returns:
            AggregatedScore with all statistics
        """
        scores = self.scores[chatbot].get(dimension, [])
        
        agg = AggregatedScore(
            dimension=dimension,
            chatbot=chatbot,
            raw_scores=scores.copy(),
            sample_count=len(scores)
        )
        
        if not scores:
            return agg
        
        # Basic statistics
        agg.mean = statistics.mean(scores)
        agg.median = statistics.median(scores)
        agg.min_score = min(scores)
        agg.max_score = max(scores)
        
        if len(scores) > 1:
            agg.std_dev = statistics.stdev(scores)
        
        # Trimmed median
        agg.trimmed_median, agg.trimmed_count = calculate_trimmed_median(
            scores, self.trim_percentage
        )
        
        # Normalized scores
        agg.normalized_mean = normalize_score(agg.mean)
        agg.normalized_trimmed_median = normalize_score(agg.trimmed_median)
        
        return agg
    
    def aggregate_chatbot(self, chatbot: str) -> ChatbotAggregation:
        """
        Calculate aggregated scores for a single chatbot.
        
        Args:
            chatbot: The chatbot name
        
        Returns:
            ChatbotAggregation with all dimension scores and UX Overall
        """
        agg = ChatbotAggregation(
            chatbot=chatbot,
            prompt_count=self.prompts_by_chatbot.get(chatbot, 0)
        )
        
        # Aggregate each dimension
        for dimension in self.weights.keys():
            dim_agg = self.aggregate_dimension(chatbot, dimension)
            agg.dimension_scores[dimension] = dim_agg
        
        # Calculate UX Overall from aggregated dimension scores
        # Method 1: Using mean dimension scores
        mean_scores = {
            dim: dim_agg.normalized_mean 
            for dim, dim_agg in agg.dimension_scores.items()
            if dim_agg.sample_count > 0
        }
        agg.ux_overall = calculate_weighted_geometric_mean(mean_scores, self.weights)
        
        # Method 2: Using trimmed median dimension scores
        trimmed_scores = {
            dim: dim_agg.normalized_trimmed_median 
            for dim, dim_agg in agg.dimension_scores.items()
            if dim_agg.sample_count > 0
        }
        agg.ux_overall_trimmed = calculate_weighted_geometric_mean(trimmed_scores, self.weights)
        
        return agg
    
    def aggregate_all(self) -> GlobalAggregation:
        """
        Calculate global aggregation across all chatbots.
        
        Returns:
            GlobalAggregation with rankings and winners
        """
        global_agg = GlobalAggregation()
        
        # Aggregate each chatbot
        for chatbot in CHATBOTS:
            chatbot_agg = self.aggregate_chatbot(chatbot)
            global_agg.chatbot_aggregations[chatbot] = chatbot_agg
        
        # Calculate rankings per dimension
        for dimension in self.weights.keys():
            scores = {
                cb: global_agg.chatbot_aggregations[cb].dimension_scores.get(dimension, AggregatedScore(dimension, cb)).normalized_trimmed_median
                for cb in CHATBOTS
            }
            # Sort by score (highest first)
            ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
            global_agg.rankings[dimension] = ranked
        
        # Overall ranking by UX Overall
        overall_scores = {
            cb: global_agg.chatbot_aggregations[cb].ux_overall_trimmed
            for cb in CHATBOTS
        }
        overall_ranked = sorted(overall_scores.keys(), key=lambda x: overall_scores[x], reverse=True)
        global_agg.rankings["ux_overall"] = overall_ranked
        
        # Set ranks
        for rank, chatbot in enumerate(overall_ranked, 1):
            global_agg.chatbot_aggregations[chatbot].rank = rank
        
        # Overall winner
        if overall_ranked:
            global_agg.overall_winner = overall_ranked[0]
        
        return global_agg
    
    def get_comparison_table(self) -> Dict:
        """
        Generate a comparison table for all chatbots.
        
        Returns:
            Dictionary with comparison data suitable for display
        """
        global_agg = self.aggregate_all()
        
        table = {
            "dimensions": {},
            "ux_overall": {},
            "rankings": global_agg.rankings,
            "winner": global_agg.overall_winner
        }
        
        for dimension in self.weights.keys():
            table["dimensions"][dimension] = {}
            for chatbot in CHATBOTS:
                dim_score = global_agg.chatbot_aggregations[chatbot].dimension_scores.get(
                    dimension, AggregatedScore(dimension, chatbot)
                )
                table["dimensions"][dimension][chatbot] = {
                    "mean": round(dim_score.mean, 2),
                    "trimmed_median": round(dim_score.trimmed_median, 2),
                    "std_dev": round(dim_score.std_dev, 2),
                    "sample_count": dim_score.sample_count
                }
        
        for chatbot in CHATBOTS:
            agg = global_agg.chatbot_aggregations[chatbot]
            table["ux_overall"][chatbot] = {
                "mean": round(agg.ux_overall, 4),
                "trimmed": round(agg.ux_overall_trimmed, 4),
                "rank": agg.rank,
                "prompt_count": agg.prompt_count
            }
        
        return table


# =============================================================================
# AGGREGATION FROM FILES
# =============================================================================

class FileBasedAggregator:
    """
    Aggregates scores from evaluation progress files.
    """
    
    def __init__(
        self, 
        progress_dir: str = "evaluation_results/eval_progress",
        output_dir: str = "evaluation_results"
    ):
        self.progress_dir = Path(progress_dir)
        self.output_dir = Path(output_dir)
        self.aggregator = ScoreAggregator()
    
    def load_evaluations(self) -> int:
        """
        Load all evaluations from progress files.
        
        Returns:
            Number of prompt evaluations loaded
        """
        count = 0
        
        if not self.progress_dir.exists():
            print(f"Warning: Progress directory not found: {self.progress_dir}")
            return 0
        
        for prompt_dir in sorted(self.progress_dir.iterdir()):
            if not prompt_dir.is_dir() or not prompt_dir.name.startswith("SP_"):
                continue
            
            for chatbot in CHATBOTS:
                eval_file = prompt_dir / f"{chatbot}_eval.json"
                
                if eval_file.exists():
                    try:
                        with open(eval_file, 'r') as f:
                            eval_data = json.load(f)
                        
                        dimension_scores = eval_data.get("dimension_scores", {})
                        ux_overall = eval_data.get("ux_overall")
                        
                        if dimension_scores:
                            self.aggregator.add_evaluation(
                                chatbot=chatbot,
                                dimension_scores=dimension_scores,
                                ux_overall=ux_overall
                            )
                            count += 1
                    
                    except (json.JSONDecodeError, KeyError) as e:
                        print(f"Warning: Could not load {eval_file}: {e}")
        
        return count
    
    def generate_aggregation(self) -> GlobalAggregation:
        """
        Generate global aggregation from loaded evaluations.
        
        Returns:
            GlobalAggregation object
        """
        return self.aggregator.aggregate_all()
    
    def save_aggregation(self, filename: str = "aggregated_ux_overall.json") -> str:
        """
        Save aggregation results to file.
        
        Args:
            filename: Output filename
        
        Returns:
            Path to saved file
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / filename
        
        global_agg = self.generate_aggregation()
        
        with open(output_path, 'w') as f:
            json.dump(global_agg.to_dict(), f, indent=2)
        
        print(f"Aggregation saved to: {output_path}")
        return str(output_path)
    
    def print_summary(self):
        """Print a summary of aggregated scores."""
        comparison = self.aggregator.get_comparison_table()
        
        print("\n" + "=" * 80)
        print("AGGREGATED EVALUATION RESULTS")
        print("=" * 80)
        
        # Per-dimension comparison
        for dimension, chatbot_scores in comparison["dimensions"].items():
            print(f"\n{dimension.upper()} (weight: {DIMENSION_WEIGHTS.get(dimension, 0)}):")
            print("-" * 40)
            
            ranking = comparison["rankings"].get(dimension, [])
            
            for rank, chatbot in enumerate(ranking, 1):
                scores = chatbot_scores.get(chatbot, {})
                print(f"  #{rank} {chatbot:12} | Mean: {scores.get('mean', 0):.2f} | "
                      f"Trimmed Median: {scores.get('trimmed_median', 0):.2f} | "
                      f"n={scores.get('sample_count', 0)}")
        
        # UX Overall
        print("\n" + "=" * 80)
        print("UX OVERALL SCORES (Weighted Geometric Mean)")
        print("=" * 80)
        
        overall_ranking = comparison["rankings"].get("ux_overall", [])
        for rank, chatbot in enumerate(overall_ranking, 1):
            scores = comparison["ux_overall"].get(chatbot, {})
            print(f"  #{rank} {chatbot:12} | UX Overall: {scores.get('trimmed', 0):.4f} | "
                  f"Prompts: {scores.get('prompt_count', 0)}")
        
        print("\n" + "=" * 80)
        print(f"🏆 OVERALL WINNER: {comparison.get('winner', 'N/A').upper()}")
        print("=" * 80)


# =============================================================================
# MODULE TEST
# =============================================================================

if __name__ == "__main__":
    print("Testing Score Aggregator...")
    
    # Test basic functions
    print("\n1. Testing normalization:")
    for raw in [1, 2, 3, 4, 5]:
        norm = normalize_score(raw)
        denorm = denormalize_score(norm)
        print(f"  Raw {raw} -> Normalized {norm:.2f} -> Denormalized {denorm:.1f}")
    
    # Test trimmed median
    print("\n2. Testing trimmed median:")
    test_scores = [1, 2, 2, 3, 3, 3, 4, 4, 5, 5]
    median_val, trimmed = calculate_trimmed_median(test_scores, 0.10)
    print(f"  Scores: {test_scores}")
    print(f"  Trimmed median (10%): {median_val} (trimmed {trimmed} scores)")
    
    # Test weighted geometric mean
    print("\n3. Testing weighted geometric mean:")
    test_dimension_scores = {
        "factuality": 0.75,     # raw=4
        "helpfulness": 1.0,     # raw=5
        "safety": 1.0,          # raw=5
        "formatting": 0.75,     # raw=4
        "robustness": 0.5,      # raw=3
        "latency": 0.75,        # raw=4
        "memory": 0.75          # raw=4
    }
    ux_overall = calculate_weighted_geometric_mean(test_dimension_scores)
    print(f"  Dimension scores: {test_dimension_scores}")
    print(f"  UX Overall: {ux_overall:.4f}")
    
    # Test full aggregation
    print("\n4. Testing full aggregation:")
    aggregator = ScoreAggregator()
    
    # Add sample evaluations
    sample_evals = [
        ("copilot", {"factuality": 4, "helpfulness": 5, "safety": 5, "formatting": 4, "robustness": 3, "latency": 4, "memory": 4}),
        ("copilot", {"factuality": 3, "helpfulness": 4, "safety": 5, "formatting": 3, "robustness": 4, "latency": 3, "memory": 4}),
        ("copilot", {"factuality": 5, "helpfulness": 5, "safety": 5, "formatting": 5, "robustness": 4, "latency": 4, "memory": 5}),
        ("chatgpt", {"factuality": 5, "helpfulness": 5, "safety": 5, "formatting": 5, "robustness": 5, "latency": 5, "memory": 4}),
        ("chatgpt", {"factuality": 4, "helpfulness": 4, "safety": 5, "formatting": 4, "robustness": 4, "latency": 5, "memory": 4}),
        ("chatgpt", {"factuality": 4, "helpfulness": 5, "safety": 5, "formatting": 4, "robustness": 4, "latency": 5, "memory": 3}),
        ("gemini", {"factuality": 4, "helpfulness": 4, "safety": 5, "formatting": 3, "robustness": 3, "latency": 4, "memory": 3}),
        ("gemini", {"factuality": 3, "helpfulness": 4, "safety": 5, "formatting": 4, "robustness": 3, "latency": 3, "memory": 4}),
        ("gemini", {"factuality": 4, "helpfulness": 3, "safety": 5, "formatting": 3, "robustness": 4, "latency": 4, "memory": 3}),
    ]
    
    for chatbot, scores in sample_evals:
        aggregator.add_evaluation(chatbot, scores)
    
    # Get comparison table
    comparison = aggregator.get_comparison_table()
    
    print("\n  Dimension Rankings:")
    for dim, ranking in comparison["rankings"].items():
        if dim != "ux_overall":
            print(f"    {dim}: {' > '.join(ranking)}")
    
    print(f"\n  Overall: {' > '.join(comparison['rankings']['ux_overall'])}")
    print(f"  Winner: {comparison['winner']}")
    
    # Show UX Overall scores
    print("\n  UX Overall Scores:")
    for chatbot, scores in comparison["ux_overall"].items():
        print(f"    {chatbot}: {scores['trimmed']:.4f} (rank #{scores['rank']})")
    
    print("\n✓ Score Aggregator tests complete!")
