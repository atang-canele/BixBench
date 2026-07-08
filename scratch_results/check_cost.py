"""Check OpenRouter spend. Run: uv run python scratch_results/check_cost.py"""
import os, json, urllib.request
from dotenv import load_dotenv

load_dotenv(".env")
key = os.environ["OPENROUTER_API_KEY"]


def get(url):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    return json.load(urllib.request.urlopen(req))["data"]


k = get("https://openrouter.ai/api/v1/key")
c = get("https://openrouter.ai/api/v1/credits")
print(f"This key:    used ${k['usage']:.6f}  | cap ${k['limit']}  | cap remaining ${k['limit_remaining']:.4f}")
print(f"Account:     granted ${c['total_credits']:.2f}  | used ${c['total_usage']:.2f}  | ACTUALLY LEFT ${c['total_credits'] - c['total_usage']:.2f}")
