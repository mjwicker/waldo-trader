from datetime import datetime
from typing import Dict, List

class ResearchAgent:
    """Simple research layer that suggests tickers for each strategy type."""
    
    def __init__(self):
        self.known_growth_tickers = ["SPY", "QQQ", "ARKK", "NVDA", "TSLA"]
        self.known_stable_tickers = ["JNJ", "PG", "KO", "AAPL", "MSFT"]
    
    def get_candidates(self, segment: str, limit: int = 5) -> List[str]:
        """Return candidate symbols for a segment type."""
        if "growth" in segment.lower() or "momentum" in segment.lower():
            return self.known_growth_tickers[:limit]
        else:
            return self.known_stable_tickers[:limit]
    
    def analyze_market(self, market_data: Dict) -> Dict:
        """Basic market analysis — will be replaced by LLM later."""
        return {
            "timestamp": datetime.now().isoformat(),
            "recommendation": "Scan complete. Using static candidate lists for now.",
            "growth_candidates": self.get_candidates("growth"),
            "stable_candidates": self.get_candidates("stable"),
            "note": "Next version will integrate LLM for dynamic research and scoring."
        }
