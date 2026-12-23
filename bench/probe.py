import json
import sys
import urllib.request
from pathlib import Path

s = json.loads(Path(__file__).with_name("prompts.json").read_text())
for i in [0, 1, 2]:
    body = {
        "model": "muse",
        "messages": [
            {
                "role": "user",
                "content": s["prompts"][i]["prompt"] + "\n\n" + s["suffix_html"],
            }
        ],
        "max_tokens": 512,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "min_p": 0,
        "reasoning_effort": "high",
        "seed": 42,
        "cache_prompt": False,
    }
    r = json.load(
        urllib.request.urlopen(
            urllib.request.Request(
                "http://127.0.0.1:" + sys.argv[1] + "/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
        )
    )
    print(
        json.dumps({"id": s["prompts"][i]["id"], "timings": r["timings"]}), flush=True
    )
