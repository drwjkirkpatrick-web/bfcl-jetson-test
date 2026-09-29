#!/usr/bin/env python3
"""
Retest the 5 models that failed due to template issues.
Uses --chat-template-file to override with Qwen2.5 tool-use format.
Reloads server between each model with proper kill/wait.
"""
import subprocess, time, json, requests, sys, os, signal

TEMPLATE = "/home/walker/projects/bfcl-jetson-test/templates/xlam2-qwen25-tool-use.jinja"
LLAMA_SERVER = os.path.expanduser("~/llama.cpp/build/bin/llama-server")
MODELS_DIR = "/home/walker/projects/bfcl-jetson-test/models"
RESULTS_DIR = "/home/walker/projects/bfcl-jetson-test/results"
PORT = 8090

# 5 models that need template fix - all Qwen2.5-based
RETEST_MODELS = [
    {"name": "hammer2.1-3b-retest", "file": "Hammer2.1-3b.Q8_0.gguf"},
    {"name": "arch-agent-1.5b-retest", "file": "Arch-Agent-1.5B-q8_0.gguf"},
    {"name": "qwen2.5-coder-7b-retest", "file": "/home/walker/models/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf"},
]

def kill_server():
    """Kill all llama-server processes"""
    subprocess.run(["pkill", "-9", "-f", "llama-server"], capture_output=True)
    time.sleep(5)
    # Verify dead
    result = subprocess.run(["pgrep", "-f", "llama-server"], capture_output=True)
    if result.returncode == 0:
        # Force kill remaining
        for pid in result.stdout.decode().strip().split('\n'):
            if pid:
                try:
                    os.kill(int(pid), signal.SIGKILL)
                except:
                    pass
        time.sleep(3)

def launch_server(model_file):
    """Launch llama-server with custom template, wait for readiness"""
    model_path = model_file if model_file.startswith('/') else os.path.join(MODELS_DIR, model_file)
    env = os.environ.copy()
    env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"] = "1"
    
    cmd = [
        LLAMA_SERVER,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-ngl", "99",
        "-c", "8192",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-b", "512", "-ub", "512",
        "-fa", "on",
        "--jinja",
        "--chat-template-file", TEMPLATE,
        "-np", "1", "-t", "6",
        "--temp", "0.0", "--top-k", "1",
        "--repeat-penalty", "1.0",
        "--fit", "off",
    ]
    
    proc = subprocess.Popen(
        cmd, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid
    )
    
    # Wait up to 60s for server
    for i in range(30):
        time.sleep(2)
        try:
            r = requests.get(f"http://127.0.0.1:{PORT}/health", timeout=2)
            if r.status_code == 200:
                return proc
        except:
            pass
        # Check if process died
        if proc.poll() is not None:
            return None
    
    return None

def run_tests(model_name):
    """Run the BFCL test suite"""
    result = subprocess.run(
        [sys.executable, "scripts/bfcl_test.py",
         "--host", "127.0.0.1", "--port", str(PORT),
         "--model", model_name,
         "--output", f"results/{model_name}.json"],
        capture_output=True, text=True, timeout=600,
        cwd="/home/walker/projects/bfcl-jetson-test"
    )
    return result.stdout

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    results = []
    
    for model in RETEST_MODELS:
        print(f"\n{'='*60}")
        print(f"Retesting: {model['name']} ({model['file']})")
        print(f"{'='*60}")
        
        kill_server()
        print(f"  Launching with custom template...")
        proc = launch_server(model['file'])
        
        if proc is None:
            print(f"  FAILED to start server!")
            results.append({"name": model['name'], "score": "SERVER_FAIL"})
            continue
        
        print(f"  Server ready. Running tests...")
        output = run_tests(model['name'])
        print(output[-500:])  # Last 500 chars (results summary)
        
        # Read the result file
        result_file = os.path.join(RESULTS_DIR, f"{model['name']}.json")
        if os.path.exists(result_file):
            with open(result_file) as f:
                data = json.load(f)
                results.append({
                    "name": model['name'],
                    "score": data.get('overall_pct', 'unknown'),
                    "simple": data.get('categories', {}).get('simple', {}).get('pct', 0),
                    "multiple": data.get('categories', {}).get('multiple', {}).get('pct', 0),
                    "irrelevance": data.get('categories', {}).get('irrelevance', {}).get('pct', 0),
                })
        
        kill_server()
    
    # Summary
    print(f"\n{'='*60}")
    print("RETEST SUMMARY")
    print(f"{'='*60}")
    for r in results:
        if r['score'] == 'SERVER_FAIL':
            print(f"  {r['name']}: SERVER FAILED")
        else:
            print(f"  {r['name']}: {r['score']}%")
    
    kill_server()

if __name__ == "__main__":
    main()