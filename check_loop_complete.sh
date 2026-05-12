#!/bin/bash
# Wait for research_loop.py to finish and report results

echo "Waiting for research_loop.py to complete..."
until ! pgrep -f "python3 research_loop.py" > /dev/null; do
  sleep 5
done

echo "===== RESEARCH LOOP COMPLETE ====="
date
echo ""

# Count results and generate summary
RESULTS_DIR="results"
RESULTS_TODAY=$(find "$RESULTS_DIR" -name "backtest_20260501*" -type f 2>/dev/null | wc -l)
TSV_FILE=$(ls -t "$RESULTS_DIR"/backtest_20260501.tsv 2>/dev/null | head -1)

if [ -f "$TSV_FILE" ]; then
  LINES=$(wc -l < "$TSV_FILE")
  echo "Results file: $(basename "$TSV_FILE")"
  echo "Total backtest results: $((LINES - 1)) (excluding header)"
  echo ""
  echo "Top 5 results by Sharpe ratio:"
  tail -5 "$TSV_FILE"
else
  echo "No TSV results file found"
fi

echo ""
echo "Total result files for 2026-05-01: $RESULTS_TODAY"
