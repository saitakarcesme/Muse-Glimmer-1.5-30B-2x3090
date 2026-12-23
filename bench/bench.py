import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

HERE = os.path.dirname(os.path.abspath(__file__))


def run_one(profile, prompt_text):
    body = {
        "model": profile["model"],
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": profile["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
        **profile["extra"],
    }
    req = urllib.request.Request(
        profile["url"],
        json.dumps(body).encode(),
        {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + profile["key"],
        },
    )
    start = time.time()
    first = first_answer = timings = None
    reasoning_chars, content, usage, finish = 0, [], None, None
    with urllib.request.urlopen(req, timeout=7200) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("timings"):
                timings = chunk["timings"]
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                now = time.time()
                if delta.get("reasoning_content"):
                    first = first or now
                    reasoning_chars += len(delta["reasoning_content"])
                if delta.get("content"):
                    first = first or now
                    first_answer = first_answer or now
                    content.append(delta["content"])
                finish = choice.get("finish_reason") or finish
    end = time.time()
    text = "".join(content)
    # Some servers leave the think block inline instead of in reasoning_content.
    if "</think>" in text and not reasoning_chars:
        head, _, text = text.partition("</think>")
        reasoning_chars = len(head.replace("<think>", ""))
    completion = (usage or {}).get("completion_tokens")
    decode_start = first or start
    return {
        "wall_s": round(end - start, 1),
        "ttft_s": round((first or end) - start, 2),
        "answer_start_s": round((first_answer or end) - start, 1),
        "completion_tokens": completion,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "decode_tok_s": round(completion / max(end - decode_start, 1e-6), 1)
        if completion
        else None,
        "e2e_tok_s": round(completion / (end - start), 1) if completion else None,
        "finish": finish,
        "reasoning_chars": reasoning_chars,
        "answer_chars": len(text),
        "timings": timings,
        "content": text,
    }


def extract_html(text):
    blocks = re.findall(r"```(?:html|HTML)?\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return max(blocks, key=len)
    start = text.find("<!DOCTYPE")
    if start < 0:
        start = text.lower().find("<html")
    return text[start:] if start >= 0 else None


ports = sys.argv[2:]
if not ports:
    raise SystemExit("usage: python bench.py NEW_OUTPUT_DIR PORT [PORT]")
out = Path(sys.argv[1])
out.mkdir()
spec = json.loads(Path(HERE, "prompts.json").read_text())
sampling = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "min_p": 0,
    "repeat_penalty": 1,
    "presence_penalty": 0,
    "seed": 42,
    "reasoning_effort": "high",
    "cache_prompt": False,
}
q = Queue()
for p in spec["prompts"]:
    q.put(p)


def worker(port):
    profile = {
        "url": f"http://127.0.0.1:{port}/v1/chat/completions",
        "key": "local",
        "model": "muse",
        "max_tokens": 32768,
        "extra": sampling,
    }
    while True:
        try:
            p = q.get_nowait()
        except Empty:
            return
        name = p["id"]
        print("start", port, name, flush=True)
        r = run_one(profile, p["prompt"] + "\n\n" + spec["suffix_html"])
        r.update(id=name, port=port)
        html = extract_html(r.pop("content"))
        if html:
            (out / (name + ".html")).write_text(html)
        r["html_chars"] = len(html or "")
        print(r, flush=True)
        (out / (name + ".json")).write_text(json.dumps(r, indent=2))


start = time.monotonic()
with ThreadPoolExecutor(len(ports)) as pool:
    list(pool.map(worker, ports))
elapsed = time.monotonic() - start
rows = [json.loads((out / (p["id"] + ".json")).read_text()) for p in spec["prompts"]]
if len(ports) == 1:
    elapsed = sum(r["wall_s"] for r in rows)
total = sum(x["completion_tokens"] for x in rows)
summary = {
    "elapsed": elapsed,
    "tokens": total,
    "tok_s": total / elapsed,
    "sampling": sampling,
    "results": rows,
}
(out / "results.json").write_text(json.dumps(summary, indent=2))
print(elapsed, total, total / elapsed)
