"""Generate bonsai_free_agent_server.ipynb. Run: python3 make_notebook.py"""
import ast
import json
from pathlib import Path

HERE = Path(__file__).parent
cells = []


def md(src):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)})


def code(src):
    src = src.strip("\n")
    ast.parse(src)  # fail early on syntax errors
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": src.splitlines(True)})


md(r'''
# Free coding-agent server: Bonsai 2.5 27B on a Colab T4 (multi-agent video demo)

Run on a **Colab GPU runtime** (`Runtime → Change runtime type → T4 GPU`), not a Local Runtime. Run cells top to bottom.

```text
Laptop (smolagents team)          ──HTTPS + API key──► Cloudflare tunnel ──► auth proxy ──► llama-server (Bonsai 27B, T4)
```

What is different from the first notebook
* **API key**: a small proxy in front of llama-server rejects requests without `Authorization: Bearer <key>`. The key is random per run.
* **Real context size**: the server is relaunched with a larger context and the config prints the context it *actually* got, instead of a guessed number.
* **Token-speed benchmark** (cell 7): time to first token and decode speed at several prompt sizes, locally and through the public tunnel, plus a cache-reuse check.
* Tunnels: Cloudflare first, then localhost.run. The plain-HTTP `bore.pub` fallback was removed because it would send your key unencrypted.

Not tested by the author: this notebook has only been syntax-checked, not run on Colab.
''')

code(r'''
# Cell 2: Verify GPU runtime and client dependencies
import importlib.util, os, platform, shutil, subprocess, sys

print("=== Runtime Environment ===")
print(f"OS      : {platform.system()} {platform.release()} ({platform.machine()})")
print(f"Python  : {sys.version.split()[0]}")
print(f"Workdir : {os.getcwd()}")
if not shutil.which("nvidia-smi"):
    raise RuntimeError("nvidia-smi not found. Runtime -> Change runtime type -> T4 GPU.")
out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
                     capture_output=True, text=True, check=True).stdout.strip()
print("\n=== GPU Detected ===")
for i, line in enumerate(out.splitlines()):
    print(f"  [{i}] {line}")
missing = [p for p in ("openai", "requests") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
print("Client dependencies ready.")
''')

code(r'''
# Cell 3: Clone Bonsai-demo and download the model (skipped if already present)
import os, subprocess
from pathlib import Path

REPO_URL = "https://github.com/PrismML-Eng/Bonsai-demo.git"
REPO_DIR = Path("./Bonsai-demo")
MODELS_DIR = REPO_DIR / "models"

if not REPO_DIR.exists():
    subprocess.check_call(["git", "clone", REPO_URL, str(REPO_DIR)])
ggufs = list(MODELS_DIR.rglob("*.gguf")) if MODELS_DIR.exists() else []
if ggufs:
    for f in sorted(ggufs):
        print(f"Already downloaded: {f} ({f.stat().st_size / 1024**3:.2f} GB)")
else:
    env = os.environ.copy()
    env.update({"BONSAI_OPENWEBUI": "0", "BONSAI_CODE_INTERPRETER": "0", "HF_HUB_DISABLE_XET": "1"})
    proc = subprocess.Popen(["bash", "setup.sh"], cwd=str(REPO_DIR), env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    if proc.wait() != 0:
        raise RuntimeError("setup.sh failed")
    print("Setup complete.")
''')

code(r'''
# Cell 4: Start llama-server with a larger context, then verify the context it really got
import glob, json, os, re, site, signal, subprocess, sys, time
from pathlib import Path
import requests

CTX_TARGETS = [32768, 16384]   # tried in order; first one that becomes healthy wins
LLAMA_PORT = 8081
REPO_DIR = Path("./Bonsai-demo")
LOG_PATH = Path("bonsai_server.log").resolve()
CUDA_BIN = (REPO_DIR / "bin" / "cuda" / "llama-server").resolve()
SCRIPT = (REPO_DIR / "scripts" / "start_llama_server.sh").resolve()


def cuda_lib_dirs():
    c = [str((REPO_DIR / "bin" / "cuda").resolve()), "/usr/local/cuda/lib64", "/usr/local/nvidia/lib64"]
    c += sorted(glob.glob("/usr/local/cuda-12*/lib64"))
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        c += sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    seen = []
    for d in c:
        if os.path.isdir(d) and d not in seen:
            seen.append(d)
    return seen


def prepare_env():
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(cuda_lib_dirs() + [env.get("LD_LIBRARY_PATH", "")])
    out = subprocess.check_output(["ldd", str(CUDA_BIN)], env=env, text=True)
    if any("not found" in l for l in out.splitlines()):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"])
        env["LD_LIBRARY_PATH"] = ":".join(cuda_lib_dirs() + [os.environ.get("LD_LIBRARY_PATH", "")])
    return env


def healthy(port):
    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200
    except requests.RequestException:
        return False


original = SCRIPT.read_text()
print("=== start_llama_server.sh (first 60 lines) ===")
print("\n".join(original.splitlines()[:60]))

subprocess.run(["pkill", "-f", "llama-server"], check=False)
time.sleep(2)
env = prepare_env()
env["PORT"] = str(LLAMA_PORT)

server_proc, ACTUAL_CTX = None, None
for ctx in CTX_TARGETS:
    patched = original.replace("16384", str(ctx))
    patched = re.sub(r"(--ctx-size|-c)([ =])\d+", rf"\g<1>\g<2>{ctx}", patched)
    if patched == original and ctx != 16384:
        print(f"Note: no context setting found to change for {ctx}; script left as is.")
    p = (REPO_DIR / "scripts" / "start_llama_server_ctx.sh").resolve()
    p.write_text(patched)
    print(f"\nStarting server with requested context {ctx} ...")
    log_f = open(LOG_PATH, "w", encoding="utf-8")
    server_proc = subprocess.Popen(["bash", str(p)], cwd=str(REPO_DIR.resolve()), env=env, stdin=subprocess.DEVNULL,
                                   stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + 180
    while time.time() < deadline and server_proc.poll() is None and not healthy(LLAMA_PORT):
        time.sleep(2)
    if healthy(LLAMA_PORT):
        break
    print(f"Context {ctx} failed (see log tail below); trying next.")
    print(LOG_PATH.read_text(errors="replace")[-1200:])
    try:
        os.killpg(server_proc.pid, signal.SIGKILL)
    except Exception:
        pass
    time.sleep(2)
else:
    raise RuntimeError("llama-server did not start with any context size.")

models = requests.get(f"http://127.0.0.1:{LLAMA_PORT}/v1/models", timeout=10).json()
MODEL_ID = models["data"][0]["id"]
ACTUAL_CTX = models["data"][0].get("meta", {}).get("n_ctx")
print(f"\nServer healthy. MODEL_ID={MODEL_ID}")
print(f"Actual context window reported by server: {ACTUAL_CTX}")
print(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv"], text=True))
''')

code(r'''
# Cell 5: API-key proxy in front of the server
import http.server, re, secrets, shutil, socketserver, subprocess, threading, time
from pathlib import Path
import requests

PROXY_PORT = 8090
API_KEY = "tf-" + secrets.token_urlsafe(24)
UPSTREAM = f"http://127.0.0.1:{LLAMA_PORT}"


class AuthProxy(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code, body=b""):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        if self.path != "/health" and self.headers.get("Authorization", "") != f"Bearer {API_KEY}":
            return self._send(401, b'{"error":"missing or wrong API key"}')
        headers = {"Accept-Encoding": "identity"}
        for k in ("Content-Type", "Accept"):
            if self.headers.get(k):
                headers[k] = self.headers[k]
        try:
            r = requests.request(self.command, UPSTREAM + self.path, data=body, headers=headers, stream=True, timeout=900)
        except requests.RequestException as exc:
            return self._send(502, str(exc).encode())
        self.send_response(r.status_code)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            for chunk in r.iter_content(chunk_size=None):
                if chunk:
                    self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                    self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError):
            r.close()

    do_GET = do_POST = do_OPTIONS = _handle

    def log_message(self, *a):
        pass


class Threaded(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


try:
    proxy_server.shutdown()
except Exception:
    pass
class CorsProxy(AuthProxy):
    """Adds CORS so a browser page (e.g. an agent UI) can call the endpoint; preflight needs no key."""

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, Accept, X-Requested-With")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()


proxy_server = Threaded(("127.0.0.1", PROXY_PORT), CorsProxy)
threading.Thread(target=proxy_server.serve_forever, daemon=True).start()
assert requests.get(f"http://127.0.0.1:{PROXY_PORT}/v1/models").status_code == 401, "proxy should reject no key"
assert requests.get(f"http://127.0.0.1:{PROXY_PORT}/v1/models", headers={"Authorization": f"Bearer {API_KEY}"}).status_code == 200
print("Auth proxy OK (401 without key, 200 with key).")
''')

code(r'''
# Cell 6: Public tunnel (Cloudflare with retries, then localhost.run) and the settings for your agents
# Safe to re-run on its own if the tunnel fails: the proxy from cell 5 keeps running.
import re, shutil, subprocess, time
from pathlib import Path
import requests

TUNNEL_LOG = Path("tunnel.log").resolve()
for pat in ("cloudflared tunnel", "localhost.run"):
    subprocess.run(["pkill", "-f", pat], check=False)
time.sleep(1)


def start_cloudflared(port):
    cf = Path("/usr/local/bin/cloudflared")
    if not shutil.which("cloudflared") and not cf.exists():
        subprocess.check_call(["curl", "-fsSL", "-o", str(cf),
                               "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"])
        cf.chmod(0o755)
    cmd = shutil.which("cloudflared") or str(cf)
    pat = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for proto in ("auto", "http2"):   # QUIC (auto) can be blocked; http2 is the fallback
        print(f"Cloudflare quick tunnel, protocol={proto} ...")
        log_f = open(TUNNEL_LOG, "w")
        proc = subprocess.Popen([cmd, "tunnel", "--no-autoupdate", "--protocol", proto, "--url", f"http://127.0.0.1:{port}"],
                                stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        end = time.time() + 45
        while time.time() < end and proc.poll() is None:
            t = TUNNEL_LOG.read_text(errors="replace")
            m = pat.search(t)
            if m and "Registered tunnel connection" in t:
                return m.group(0)
            if "429" in t and "Tunnelstore request failed" in t:
                break
            time.sleep(1)
        print("  failed. Log tail:\n" + TUNNEL_LOG.read_text(errors="replace")[-600:])
        proc.terminate()
        time.sleep(1)


def start_localhost_run(port):
    if not shutil.which("ssh"):
        return None
    print("localhost.run (free tier can be slow) ...")
    log_f = open(TUNNEL_LOG, "w")
    proc = subprocess.Popen(["ssh", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
                             "-o", "ServerAliveInterval=30", "-T", "-R", f"80:127.0.0.1:{port}", "nokey@localhost.run"],
                            stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    # addresses look like https://abc123.lhr.life or https://abc123.app.lhr.life (extra label)
    pat = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")
    bare = re.compile(r"\b([a-z0-9]{8,}(?:\.[a-z0-9-]+)*\.lhr\.life)\b")
    end = time.time() + 40
    while time.time() < end and proc.poll() is None:
        t = TUNNEL_LOG.read_text(errors="replace")
        m = pat.search(t)
        if m:
            return m.group(0)
        m = bare.search(t)
        if m:
            return "https://" + m.group(1)
        time.sleep(1)
    proc.terminate()


TUNNEL_URL = None
for starter in (start_cloudflared, start_localhost_run):
    try:
        TUNNEL_URL = starter(PROXY_PORT)
    except Exception as exc:
        print(f"{starter.__name__} failed: {exc}")
    if TUNNEL_URL:
        print(f"Tunnel from {starter.__name__}: {TUNNEL_URL}")
        break
if not TUNNEL_URL:
    print(TUNNEL_LOG.read_text(errors="replace")[-1500:])
    raise RuntimeError("No tunnel provider worked.")

BASE_URL = f"{TUNNEL_URL}/v1"
ok = False
for _ in range(15):
    try:
        r = requests.get(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=10)
        ok = r.status_code == 200
        if ok:
            break
    except requests.RequestException:
        pass
    time.sleep(3)
print(f"Tunnel reachable from inside Colab: {ok}")

print("\n" + "=" * 64)
print("SETTINGS FOR YOUR AGENTS (OpenAI-compatible endpoint)")
print("=" * 64)
print(f"Base URL : {BASE_URL}")
print(f"API key  : {API_KEY}")
print(f"Model    : {MODEL_ID}")
print(f"Context  : {ACTUAL_CTX} tokens (keep agent prompts well below this)")
print("\nTest from your laptop:")
print(f'curl -s -H "Authorization: Bearer {API_KEY}" {BASE_URL}/models | head -c 300')
print("\n--- Paste on your laptop (from the repo folder) to run the agent team ---")
print(f'export TUNNEL_BASE_URL="{BASE_URL}" TUNNEL_KEY="{API_KEY}" MODEL_ID="{MODEL_ID}"')
print("./.venv/bin/python team.py")
print("\nKeep this output private: anyone with URL + key can use your GPU session. Rerun cell 5 for a new key.")
''')

code(r'''
# Cell 7: Token-speed benchmark (time to first token, decode speed, cache reuse), local proxy vs public tunnel
import json, random, time
import requests

HEAD = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
FILLER = ("Routing tables map prefixes to next hops while caches trade memory for latency; engineers argue about "
          "consistency, retries and backpressure across services. ")


def count_tokens(text):
    r = requests.post(f"http://127.0.0.1:{LLAMA_PORT}/tokenize", json={"content": text}, timeout=30)
    return len(r.json()["tokens"])


def make_prompt(target_tokens, salt):
    reps = max(1, int(target_tokens * 4 / len(FILLER)))
    text = f"[run {salt}] " + FILLER * reps
    n = count_tokens(text)
    reps = max(1, int(reps * target_tokens / max(n, 1)))
    return f"[run {salt}] " + FILLER * reps,


def run(base, prompt, max_tokens=64):
    body = {"model": MODEL_ID, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": max_tokens,
            "temperature": 0.2, "messages": [{"role": "user", "content": prompt + "\n\nReply with one short sentence."}]}
    t0 = time.time()
    first, chunks, usage = None, 0, None
    with requests.post(f"{base}/chat/completions", headers=HEAD, json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    chunks += 1
                    if first is None:
                        first = time.time()
    end = time.time()
    ptok = usage["prompt_tokens"] if usage else None
    ctok = usage["completion_tokens"] if usage else chunks
    ttft = (first - t0) if first else None
    dec = (ctok - 1) / (end - first) if first and end > first and ctok > 1 else None
    return {"prompt_tokens": ptok, "ttft_s": ttft, "decode_tok_s": dec, "completion_tokens": ctok}


def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


sizes = [s for s in (500, 2000, 6000, 12000, 24000) if s < (ACTUAL_CTX or 16384) - 300]
local = f"http://127.0.0.1:{PROXY_PORT}/v1"
rows = []
print(f"{'target':>7} {'prompt_tok':>10} {'path':>7} {'TTFT s':>8} {'prefill tok/s':>14} {'decode tok/s':>13}")
for size in sizes:
    for label, base in (("local", local), ("tunnel", BASE_URL)):
        prompt = make_prompt(size, random.randint(0, 10**9))[0]   # fresh prompt per path so neither hits the cache
        try:
            res = run(base, prompt)
        except Exception as exc:
            print(f"{size:>7} {'':>10} {label:>7} FAILED: {exc}")
            continue
        pre = res["prompt_tokens"] / res["ttft_s"] if res["prompt_tokens"] and res["ttft_s"] else None
        rows.append((size, label, res))
        print(f"{size:>7} {str(res['prompt_tokens']):>10} {label:>7} {fmt(res['ttft_s']):>8} {fmt(pre,0):>14} {fmt(res['decode_tok_s'],1):>13}")

# Cache reuse: same long prefix, different last line, as an agent loop would send
size = max([s for s in sizes if s <= 6000] or sizes[:1])
base_prompt = make_prompt(size, "cache-test")[0]
print(f"\nCache reuse check (~{size} token shared prefix, local path):")
for i, tail in enumerate(["first call", "second call, same prefix", "third call, same prefix"]):
    res = run(local, base_prompt + f"\nNote: {tail}.")
    print(f"  call {i+1}: TTFT {fmt(res['ttft_s'])}s (prompt {res['prompt_tokens']} tok)")
print("\nRead this: TTFT ~ prompt_tokens / prefill speed. A harness that sends N tokens of system prompt + tools pays that on the first call; "
      "later calls should drop sharply if prefix caching works.")
''')

code(r'''
# Cell 8: Tool-calling sanity check through the protected tunnel
from openai import OpenAI
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file and return its contents.",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
msgs = [{"role": "system", "content": "You are a coding agent. Use tools to read files before answering."},
        {"role": "user", "content": "What does src/cart.py do?"}]
resp = client.chat.completions.create(model=MODEL_ID, messages=msgs, tools=tools, max_tokens=512)
m = resp.choices[0].message
print("Tool calls:", [(t.function.name, t.function.arguments) for t in (m.tool_calls or [])] or "none")
print("Text:", (m.content or "")[:300])
''')

code(r'''
# Cell 9 (optional): keep-alive monitor. Interrupt (stop button) when done. Free Colab can still disconnect idle or long sessions.
import subprocess, time
try:
    while True:
        g = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], text=True).strip()
        print(time.strftime("%H:%M:%S"), "| GPU", g, "| tunnel", BASE_URL)
        time.sleep(60)
except KeyboardInterrupt:
    print("stopped monitor (server and tunnel keep running)")
''')

md(r'''
## Laptop side
1. Run cell 6, then copy the `export ...` line it prints into a terminal on your laptop.
2. From the repo folder: `./.venv/bin/python team.py` (needs `python3 -m venv .venv && ./.venv/bin/pip install smolagents openai pytest` once).
3. `team.py` copies `example_project/` to a fresh `workspace/` and runs a lead agent with planner, coder and tester sub-agents. It prints each model call's time and token counts.
4. Cell 7 (benchmark) gives time to first token and decode speed; run it with nothing else using the server.

Keep the Colab tab open. Free Colab can disconnect idle or long sessions; if so, rerun from cell 4 (the model files stay unless the runtime is recycled).
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = HERE / "bonsai_free_agent_server.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
