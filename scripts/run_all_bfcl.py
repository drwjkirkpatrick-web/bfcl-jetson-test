#!/usr/bin/env python3
"""
Automated BFCL test runner — launches each model, runs tests, kills server, repeats.

For each model:
  1. Kill any running llama-server
  2. Launch llama-server with --jinja (tool calling enabled)
  3. Wait for server to be ready
  4. Run bfcl_test.py against it
  5. Kill the server
  6. Save results

Usage:
  python3 run_all_bfcl.py
  python3 run_all_bfcl.py --models xlam-2-1b,xlam-2-3b
  python3 run_all_bfcl.py --new-only   # only test the 8 new models
  python3 run_all_bfcl.py --zoo-only   # only test zoo models with tool calling
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
LLAMA_SERVER = os.path.expanduser("~/llama.cpp/build/bin/llama-server")

# 8 new models from SmartEst74 research
NEW_MODELS = [
    {"name": "xlam-2-1b",      "file": "xLAM-2-1B-fc-r-Q8_0.gguf",                    "path": str(MODELS_DIR / "xLAM-2-1B-fc-r-Q8_0.gguf"),                    "size_gb": 1.65, "quant": "Q8_0"},
    {"name": "arch-agent-1.5b","file": "Arch-Agent-1.5B-q8_0.gguf",                   "path": str(MODELS_DIR / "Arch-Agent-1.5B-q8_0.gguf"),                   "size_gb": 1.65, "quant": "Q8_0"},
    {"name": "ternary-bonsai-tq2","file": "Ternary-Bonsai-8B-TQ2_0.gguf",             "path": str(MODELS_DIR / "Ternary-Bonsai-8B-TQ2_0.gguf"),               "size_gb": 2.12, "quant": "TQ2_0"},
    {"name": "ternary-bonsai-q4","file": "Ternary-Bonsai-8B-Q4_0-lossless.gguf",      "path": str(MODELS_DIR / "Ternary-Bonsai-8B-Q4_0-lossless.gguf"),       "size_gb": 4.30, "quant": "Q4_0"},
    {"name": "hammer2.1-3b",   "file": "Hammer2.1-3b.Q8_0.gguf",                      "path": str(MODELS_DIR / "Hammer2.1-3b.Q8_0.gguf"),                     "size_gb": 3.28, "quant": "Q8_0"},
    {"name": "xlam-2-3b",      "file": "xLAM-2-3B-fc-r-Q8_0.gguf",                    "path": str(MODELS_DIR / "xLAM-2-3B-fc-r-Q8_0.gguf"),                   "size_gb": 3.29, "quant": "Q8_0"},
    {"name": "nanbeige4-3b",   "file": "Nanbeige_Nanbeige4-3B-Thinking-2511-Q8_0.gguf","path": str(MODELS_DIR / "Nanbeige_Nanbeige4-3B-Thinking-2511-Q8_0.gguf"),"size_gb": 4.18, "quant": "Q8_0"},
    {"name": "xlam-2-8b",      "file": "Llama-xLAM-2-8B-fc-r-Q4_K_M.gguf",            "path": str(MODELS_DIR / "Llama-xLAM-2-8B-fc-r-Q4_K_M.gguf"),            "size_gb": 4.92, "quant": "Q4_K_M"},
]

# Zoo models with tool-calling support (>=2B, known tool-capable architecture)
ZOO_MODELS = [
    {"name": "qwen2.5-3b",          "file": "qwen2.5-3b.gguf",          "path": "/home/walker/models/new-zoo/qwen2.5-3b.gguf",               "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "qwen2.5-coder-3b",    "file": "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", "path": "/home/walker/models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", "size_gb": 4.4,  "quant": "Q4_K_M"},
    {"name": "qwen3.5-2b",          "file": "qwen3.5-2b.gguf",          "path": "/home/walker/models/bench-gguf/qwen3.5-2b.gguf",            "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "hermes3-3b-q5",       "file": "hermes3-3b-q5_k_m.gguf",   "path": "/home/walker/models/hermes3-3b-q5_k_m.gguf",                "size_gb": 2.5,  "quant": "Q5_K_M"},
    {"name": "hermes3-3b-q4",       "file": "hermes3-3b-q4_k_m.gguf",   "path": "/home/walker/models/hermes3-3b-q4_k_m.gguf",                "size_gb": 2.1,  "quant": "Q4_K_M"},
    {"name": "granite4.1-3b",       "file": "granite4.1-3b.gguf",       "path": "/home/walker/models/new-zoo/granite4.1-3b.gguf",            "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "granite4-3b",         "file": "granite4-3b.gguf",         "path": "/home/walker/models/new-zoo/granite4-3b.gguf",              "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "granite4.2-3b",       "file": "granite-4.2-3b-Q4_K_M.gguf","path": "/home/walker/models/new-zoo/granite-4.2-3b-Q4_K_M.gguf",   "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "granite3.2-2b",       "file": "granite3.2-2b.gguf",       "path": "/home/walker/models/new-zoo/granite3.2-2b.gguf",            "size_gb": 1.8,  "quant": "Q4_K_M"},
    {"name": "deepseek-r1-7b",      "file": "deepseek-r1-7b.gguf",      "path": "/home/walker/models/new-zoo/deepseek-r1-7b.gguf",           "size_gb": 4.4,  "quant": "Q4_K_M"},
    {"name": "deepseek-r1-1.5b",    "file": "deepseek-r1-1.5b.gguf",    "path": "/home/walker/models/new-zoo/deepseek-r1-1.5b.gguf",         "size_gb": 1.5,  "quant": "Q4_K_M"},
    {"name": "smallthinker-3b",     "file": "smallthinker-3b-q4_k_m.gguf","path": "/home/walker/models/smallthinker-3b-q4_k_m.gguf",         "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "ministral-3b",        "file": "ministral-3b-instruct-q5_k_m.gguf","path": "/home/walker/models/new-zoo/ministral-3b-instruct-q5_k_m.gguf","size_gb": 2.5, "quant": "Q5_K_M"},
    {"name": "llama3.2-3b",         "file": "llama3.2-3b.gguf",         "path": "/home/walker/models/new-zoo/llama3.2-3b-bench.gguf",        "size_gb": 2.0,  "quant": "Q4_K_M"},
    {"name": "qwen3.5-9b",          "file": "Qwen3.5-9B-Q3_K_S.gguf",  "path": "/home/walker/models/Qwen_Qwen3.5-9B-Q3_K_S.gguf",          "size_gb": 4.1,  "quant": "Q3_K_S"},
]

ALL_MODELS = NEW_MODELS + ZOO_MODELS

# ---------------------------------------------------------------------------
# Server Management
# ---------------------------------------------------------------------------

PORT = 8090
HOST = "127.0.0.1"

def kill_llama_server() -> None:
    """Kill any running llama-server process."""
    result = subprocess.run(
        ["pkill", "-f", "llama-server"],
        capture_output=True, text=True
    )
    time.sleep(2)
    # Verify it's dead
    result2 = subprocess.run(
        ["pgrep", "-f", "llama-server"],
        capture_output=True, text=True
    )
    if result2.stdout.strip():
        # Force kill
        subprocess.run(["pkill", "-9", "-f", "llama-server"], capture_output=True)
        time.sleep(2)

def launch_server(model_path: str) -> subprocess.Popen:
    """Launch llama-server with tool calling enabled.

    Uses --jinja for chat template processing (required for tool calling).
    Conservative context size (8K) to leave headroom on 8GB Jetson.
    Temperature 0.0 for deterministic evaluation.
    """
    env = os.environ.copy()
    env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"

    cmd = [
        LLAMA_SERVER,
        "-m", model_path,
        "--host", HOST,
        "--port", str(PORT),
        "-ngl", "99",
        "-c", "8192",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-b", "512",
        "-ub", "512",
        "-fa", "on",
        "--jinja",
        "-np", "1",
        "-t", "6",
        "--temp", "0.0",
        "--top-p", "1.0",
        "--top-k", "1",
        "--repeat-penalty", "1.0",
        "--fit", "off",
    ]

    proc = subprocess.Popen(
        cmd, env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # survives parent exit
    )
    return proc

def wait_for_server(timeout: int = 120) -> bool:
    """Wait for server to be ready by polling the /props endpoint."""
    import requests
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"http://{HOST}:{PORT}/props", timeout=3)
            if r.status_code == 200:
                return True
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(2)
    return False

def run_bfcl_test(model_name: str) -> dict | None:
    """Run the BFCL test script against the running server."""
    output_file = str(RESULTS_DIR / f"{model_name}.json")

    cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts" / "bfcl_test.py"),
        "--host", HOST,
        "--port", str(PORT),
        "--model", model_name,
        "--output", output_file,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired:
        print(f"  TIMEOUT after 1200s — reasoning model generating long CoT")
        # Save partial result if it exists
        if os.path.exists(output_file):
            with open(output_file) as f:
                return json.load(f)
        return None

    if result.returncode != 0 and not os.path.exists(output_file):
        print(f"  ERROR: {result.stderr[:200]}")
        return None

    # Read the results
    if os.path.exists(output_file):
        with open(output_file) as f:
            return json.load(f)
    return None

# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Run BFCL tests on all models")
    parser.add_argument("--new-only", action="store_true", help="Only test 8 new models")
    parser.add_argument("--zoo-only", action="store_true", help="Only test zoo models")
    parser.add_argument("--skip-existing", action="store_true", help="Skip models with existing results")
    parser.add_argument("--models", default=None, help="Comma-separated model names to test")
    args = parser.parse_args()

    # Select models to test
    if args.models:
        names = args.models.split(",")
        models = [m for m in ALL_MODELS if m["name"] in names]
    elif args.new_only:
        models = NEW_MODELS
    elif args.zoo_only:
        models = ZOO_MODELS
    else:
        models = ALL_MODELS

    # Filter to models that actually exist on disk
    testable = []
    for m in models:
        if os.path.exists(m["path"]):
            if args.skip_existing:
                result_file = RESULTS_DIR / f"{m['name']}.json"
                if result_file.exists():
                    print(f"SKIP {m['name']}: results already exist")
                    continue
            testable.append(m)
        else:
            print(f"SKIP {m['name']}: file not found at {m['path']}")

    print(f"\n{'='*70}")
    print(f"BFCL Test Runner — {len(testable)} models to test")
    print(f"{'='*70}\n")

    all_results = []
    RESULTS_DIR.mkdir(exist_ok=True)

    for i, model in enumerate(testable, 1):
        name = model["name"]
        path = model["path"]
        size = model["size_gb"]

        print(f"\n{'─'*60}")
        print(f"[{i}/{len(testable)}] {name} ({size}GB, {model['quant']})")
        print(f"{'─'*60}")

        # Kill previous server
        print("  Killing previous server...")
        kill_llama_server()
        time.sleep(3)

        # Launch new server
        print(f"  Launching {model['file']}...")
        proc = launch_server(path)

        # Wait for server
        print("  Waiting for server...", end=" ", flush=True)
        if not wait_for_server(timeout=120):
            print("TIMEOUT — server didn't start")
            kill_llama_server()
            all_results.append({"name": name, "status": "server_timeout", "accuracy": 0})
            continue
        print("READY")

        # Run tests
        print("  Running BFCL tests...")
        t0 = time.time()
        result = run_bfcl_test(name)
        elapsed = time.time() - t0

        if result:
            acc = result["accuracy"]
            correct = result["correct"]
            total = result["total"]
            cats = result.get("categories", {})
            print(f"  Result: {correct}/{total} ({acc:.1%}) in {elapsed:.0f}s")
            for cat, data in sorted(cats.items()):
                print(f"    {cat:15s}: {data['correct']}/{data['total']} ({data['accuracy']:.1%})")
            all_results.append({
                "name": name,
                "accuracy": acc,
                "correct": correct,
                "total": total,
                "categories": {c: d["accuracy"] for c, d in cats.items()},
                "time_seconds": elapsed,
                "status": "ok",
            })
        else:
            print(f"  ERROR: test failed to produce results")
            all_results.append({"name": name, "status": "test_error", "accuracy": 0})

        # Kill server
        print("  Killing server...")
        kill_llama_server()
        time.sleep(2)

    # Print final summary table
    print(f"\n{'='*70}")
    print(f"FINAL RESULTS — {len(all_results)} models tested")
    print(f"{'='*70}")
    print(f"\n{'Model':<25s} {'Overall':>8s} {'Simple':>8s} {'Multiple':>9s} {'Irrel.':>8s} {'Time':>6s}")
    print(f"{'─'*25} {'─'*8} {'─'*8} {'─'*9} {'─'*8} {'─'*6}")

    # Sort by accuracy descending
    all_results.sort(key=lambda x: x.get("accuracy", 0), reverse=True)

    for r in all_results:
        name = r["name"]
        if r.get("status") != "ok":
            print(f"{name:<25s} {'ERROR':>8s}")
            continue
        acc = r["accuracy"]
        cats = r.get("categories", {})
        simple = cats.get("simple", 0)
        multiple = cats.get("multiple", 0)
        irrelevance = cats.get("irrelevance", 0)
        t = r.get("time_seconds", 0)
        print(f"{name:<25s} {acc:>7.1%} {simple:>7.1%} {multiple:>8.1%} {irrelevance:>7.1%} {t:>5.0f}s")

    # Save combined results
    summary_file = str(RESULTS_DIR / "summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSummary saved to {summary_file}")

    return 0

if __name__ == "__main__":
    sys.exit(main())