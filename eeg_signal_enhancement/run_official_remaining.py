"""Run the remaining official walking examples and preserve metrics."""
import json
from pathlib import Path
from main import process_task

results = [process_task(name) for name in ("walking_medium_3.csv", "walking_fast_4.csv")]
out = Path(__file__).resolve().parent / "results" / "official_remaining_metrics.json"
out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(results, ensure_ascii=False, indent=2))
