# Muse Glimmer 1.5 30B on 2× RTX 3090

**234.4 tok/s combined** across eight browser coding tasks on December 23, 2026. Meta’s official INT4 Q4_K model generated 154,417 completion tokens in 658.7 seconds. Each card ran a complete copy. The first free server took the next prompt. The timer covered the whole queue, including the final stretch when only one GPU was still generating. A single answer used one GPU.

[Results](results/2026-12-23.json) · [Prompts](bench/prompts.json) · [DFlash-2 measurements](results/probes.json) · [1×3090 recipe](https://github.com/saitakarcesme/Muse-Glimmer-1.5-30B-1x3090)

## Eight timed requests

| Task | Port | Output tokens | Seconds | First token (s) | Prompt tok/s | Decode tok/s | End-to-end tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| pelican | 18171 | 25,352 | 240.9 | 0.58 | 961 | 105.5 | 105.3 |
| hexagon | 18172 | 16,246 | 143.9 | 0.45 | 1255 | 113.2 | 112.9 |
| solar | 18172 | 20,793 | 180.6 | 0.30 | 1261 | 115.3 | 115.2 |
| island | 18171 | 17,509 | 154.6 | 0.46 | 1087 | 113.5 | 113.2 |
| snake | 18172 | 24,383 | 177.3 | 0.31 | 1235 | 137.8 | 137.5 |
| landing | 18171 | 16,508 | 114.6 | 0.42 | 1128 | 144.5 | 144.1 |
| pendulum | 18172 | 18,715 | 157.0 | 0.31 | 1260 | 119.4 | 119.2 |
| galaxy | 18171 | 14,911 | 136.3 | 0.41 | 1094 | 109.7 | 109.4 |

- Port 18171 averaged 114.9 tok/s over its own active requests, with 1,065 tok/s prompt processing and 115.2 tok/s decoding.
- Port 18172 averaged 121.6 tok/s over its own active requests, with 1,253 tok/s prompt processing and 121.9 tok/s decoding.

Model loading is excluded. End-to-end speed includes reasoning. Prompt and decode rates divide the total tokens for that stage by its total server time. First token includes reasoning. The JSON also records when visible answer text began. These are short prompts, with a 32,768-token output limit. The benchmark does not establish full-window performance.

## Hardware and memory

Linux, Intel Core i5-14400F, 32 GB RAM, NVIDIA driver 620.85.02, CUDA 13, llama.cpp at [0bc838c](https://github.com/ggml-org/llama.cpp/commit/0bc838c75ca2daedab8791077f954a0b8eff0c15). Each server used one slot, GPU layers, Flash Attention and FP16 keys and values.

| Port | RTX 3090 power limit | Context | Process VRAM after warmup |
|---|---|---:|---:|
| 18172 | 420 W | 262,144 | 21,036 MiB |
| 18171 | 350 W, desktop | 65,536 | 18,348 MiB |

Memory is a snapshot from nvidia-smi, excluding other processes. The text benchmark skips the vision projector. Reduce context to 65,536 if the desktop needs more room.

## DFlash-2

Three separate probes generated 512 tokens each on the first three prompts. The table shows pooled decode tok/s for each GPU with the same window and sampling. These probes exclude the full HTML responses.

| GPU | Off | On, 15 draft tokens | Ratio |
|---|---:|---:|---:|
| GPU1 | 47.9 | 79.7 | 1.66× |
| GPU0 | 43.4 | 103.2 | 2.37× |

## Reproduce

From the repository root, use Bash, Python 3.10+, Git, CMake, curl, a CUDA toolkit with nvcc and a compatible C++ compiler. The [official weights](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) are pinned by revision and SHA-256. The download uses about 17.57 GB for the text model and drafter.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout 0bc838c75ca2daedab8791077f954a0b8eff0c15
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama-server -j 4
./download.sh
GPU0=0 GPU1=1 CTX0=65536 CTX1=262144 ./serve.sh
```

Set MODEL_DIR for a different weights directory or LLAMA_SERVER for a prebuilt binary. GPU numbers follow PCI bus order. The server binds to loopback. Keep the first terminal open and use another terminal in the same folder.

```bash
for port in 18171 18172; do
  until curl -fsS "http://127.0.0.1:$port/health"; do sleep 2; done
  python3 bench/probe.py "$port"
done
python3 bench/bench.py local-run 18171 18172
```

Use a new output directory for each run. Stop the servers with Ctrl+C. To repeat the short probes without speculation, restart with `DFLASH=0 GPU0=0 GPU1=1 CTX0=65536 CTX1=262144 ./serve.sh` and repeat the loop. The defaults use draft-dflash2 and DRAFT_MAX=15. Sampling uses high reasoning, temperature 1, top-p 0.95, top-k 64, min-p 0 and seed 42. A fixed seed does not guarantee identical output across cards or builds.

Inspect generated HTML before opening it in an isolated browser. The runner saves files locally and never executes model output.
