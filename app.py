import os
import re
import json
import time
import uuid
import threading
import subprocess
from typing import Dict, Any, List, Optional
from threading import Lock
from werkzeug.utils import secure_filename

from flask import Flask, render_template, request, jsonify

# Try to import llama_cpp with error handling
try:
    from llama_cpp import Llama
    LLAMA_AVAILABLE = True
except ImportError as e:
    print(f"Warning: llama_cpp not available: {e}")
    print("Install with: pip install llama-cpp-python")
    LLAMA_AVAILABLE = False

# =========================
# ENHANCED SETTINGS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Try different model filename patterns
MODEL_PATTERNS = [
    "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "qwen2.5-coder-7b-instruct-q4_K_M.gguf",
    "qwen2.5-coder-7b-instruct*.gguf",
    "*.gguf"  # Any GGUF file
]

MODEL_PATH = None
for pattern in MODEL_PATTERNS:
    if "*" in pattern:
        # Search for files
        import glob
        matches = glob.glob(os.path.join(BASE_DIR, pattern))
        if matches:
            MODEL_PATH = matches[0]  # Take first match
            break
    else:
        candidate = os.path.join(BASE_DIR, pattern)
        if os.path.exists(candidate):
            MODEL_PATH = candidate
            break

if not MODEL_PATH and LLAMA_AVAILABLE:
    print("Warning: No GGUF model file found!")
    print("Please download a model and place it in the app directory.")
    print("Recommended: qwen2.5-coder-7b-instruct-q4_k_m.gguf")
    print("You can download from: https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF")

WORKSPACE_DIR = os.path.join(BASE_DIR, "workspace")
os.makedirs(WORKSPACE_DIR, exist_ok=True)

UPLOAD_DIR = os.path.join(WORKSPACE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

N_CTX = 4096
N_THREADS = max(2, (os.cpu_count() or 8) // 2)

MAX_AGENT_ITERS = 8
THINKING_DEPTH = 3
MAX_REASONING_TOKENS = 1500
PARALLEL_CHECKS = False  # Disable parallel for Windows compatibility
USE_SELF_CORRECTION = True
MAX_JSON_CHARS = 350_000

ALLOWED_EXT = {".py", ".toml", ".txt", ".md", ".json", ".yml", ".yaml"}
IGNORE_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".pytest_cache", ".ruff_cache"}

# =========================
# SMART MEMORY SYSTEM - ENHANCED
# =========================
MEMORY_DIR = os.path.join(BASE_DIR, "memory")
os.makedirs(MEMORY_DIR, exist_ok=True)
MEMORY_FILE = os.path.join(MEMORY_DIR, "solutions.json")

class AgentMemory:
    def __init__(self):
        self.memory = []
        self.load()

    def load(self):
        if os.path.exists(MEMORY_FILE):
            try:
                with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                    self.memory = json.load(f)
            except:
                self.memory = []

    def save(self):
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(self.memory, f, indent=2)

    def learn(self, error_log, task_type, solution_summary, file_context=""):
        """Record a successful fix with file context."""
        # Extract error pattern
        snippet = error_log[-300:] if error_log else "general_task"
        
        # Try to extract specific error lines
        error_pattern = ""
        error_lines = error_log.split('\n')
        for line in error_lines[-10:]:  # Look at last 10 lines
            if "error" in line.lower() or "Error" in line or "exception" in line.lower():
                error_pattern = line.strip()[:150]
                break
        
        entry = {
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "type": task_type,
            "error_snippet": snippet,
            "error_pattern": error_pattern,
            "file_context": file_context,
            "solution": solution_summary
        }
        self.memory.append(entry)
        # Keep only last 100 entries to avoid memory bloat
        if len(self.memory) > 100:
            self.memory = self.memory[-100:]
        self.save()
        print(f"🧠 Memory updated! Learned from {task_type}.")

    def recall(self, error_log, file_context=""):
        """Find relevant past solutions with better matching."""
        if not error_log:
            return ""
        
        # Extract key error lines
        query_lines = error_log.lower().split('\n')
        error_keywords = []
        for line in query_lines[-5:]:  # Look at last 5 lines
            if any(kw in line for kw in ["error", "exception", "failed", "traceback", "syntax"]):
                error_keywords.extend(line.split())
        
        matches = []
        for m in self.memory:
            score = 0
            
            # Match by error pattern
            if m["error_pattern"] and any(kw in m["error_pattern"].lower() for kw in error_keywords):
                score += 3
            
            # Match by file context if provided
            if file_context and m["file_context"] and file_context in m["file_context"]:
                score += 2
            
            # Match by error snippet
            if m["error_snippet"].lower() in error_log.lower()[:500]:
                score += 1
            
            if score > 0:
                matches.append({
                    "score": score,
                    "text": f"- For similar error '{m['error_pattern']}' in {m['type']}, we fixed it by: {m['solution']}"
                })
        
        # Sort by score and return top 3
        matches.sort(key=lambda x: x["score"], reverse=True)
        return "\n".join([m["text"] for m in matches[:3]])

# Initialize Global Memory
agent_memory = AgentMemory()

# =========================
# LLM INIT with error handling
# =========================
llm = None
if LLAMA_AVAILABLE and MODEL_PATH and os.path.exists(MODEL_PATH):
    try:
        print(f"Loading model from: {MODEL_PATH}")
        llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_batch=128,
            use_mmap=True,
            verbose=False
        )
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("Trying with different parameters...")
        try:
            # Try with simpler parameters
            llm = Llama(
                model_path=MODEL_PATH,
                n_ctx=2048,  # Smaller context
                n_threads=4,  # Fewer threads
                n_batch=64,
                use_mmap=False,  # Disable mmap
                verbose=True
            )
            print("✅ Model loaded with fallback parameters")
        except Exception as e2:
            print(f"❌ Model loading failed completely: {e2}")
            llm = None
else:
    print("⚠️ Running in mock mode (no LLM)")
    print("To enable AI features, download a GGUF model and place it in the app directory")

# =========================
# MOCK LLM for testing when real model is not available
# =========================
class MockLLM:
    def create_completion(self, prompt, **kwargs):
        # Return a mock response for testing
        mock_response = {
            "choices": [{
                "text": """{
  "thinking": "I'll create a simple Flask app with tests",
  "action": "write_files",
  "files": [
    {
      "path": "src/app.py",
      "content": "from flask import Flask, jsonify\\n\\napp = Flask(__name__)\\n\\n@app.route('/')\\ndef hello():\\n    return jsonify({'message': 'Hello World'})\\n\\nif __name__ == '__main__':\\n    app.run(debug=True)"
    },
    {
      "path": "tests/test_app.py",
      "content": "import pytest\\nfrom src.app import app\\n\\n@pytest.fixture\\ndef client():\\n    with app.test_client() as client:\\n        yield client\\n\\ndef test_hello(client):\\n    response = client.get('/')\\n    assert response.status_code == 200\\n    assert b'Hello World' in response.data"
    }
  ],
  "notes": "Created a basic Flask app with test"
}"""
            }]
        }
        return mock_response

# Use mock if real LLM not available
if llm is None:
    print("⚠️ Using mock LLM for testing")
    llm = MockLLM()

# =========================
# PROMPTS
# =========================
CHAT_SYSTEM = (
    "You are a helpful assistant. Reply clearly and briefly. "
    "If the user writes in Sinhala, reply in Sinhala. "
    "If you are unsure, say you are unsure."
)

AGENT_BUILD_SYSTEM = """You are a Python coding agent.

You MUST output ONLY valid JSON (no markdown, no extra text).

Schema:
{
  "action": "write_files",
  "files": [{"path": "src/x.py", "content": "..."}, {"path": "tests/test_x.py", "content": "..."}],
  "notes": "short note"
}

Rules:
- Always create at least one file under src/
- Always create at least one pytest file under tests/
- Keep code minimal, correct, readable.
- Do NOT access network.
"""

AGENT_FIX_SYSTEM = """You are a Python bug-fixing agent.

You MUST output ONLY valid JSON (no markdown, no extra text).

Schema:
{
  "action": "write_files",
  "files": [{"path": "relative/path.py", "content": "FULL updated file content"}, ...],
  "notes": "short note"
}

Rules:
- Fix the bugs so that checks pass.
- Do NOT delete tests to make them pass.
- Prefer minimal changes.
- Only modify files that need changes.
- Do NOT access network.
"""

# =========================
# NEW PROMPT FOR SINGLE FILE FIX
# =========================
AGENT_FIX_SINGLE_SYSTEM = """You are a Python bug-fixing agent for single files.

You MUST output ONLY valid JSON (no markdown, no extra text).

Schema:
{
  "thinking": "Reasoning about the bug and fix...",
  "action": "write_files",
  "files": [{"path": "filename.py", "content": "FULL updated file content"}],
  "notes": "short note about what was fixed"
}

Rules:
- Fix ONLY the bugs in the provided file.
- Keep the original structure and imports.
- Prefer minimal changes to fix the issue.
- Ensure the fixed code follows Python best practices.
- Do NOT add unrelated features.
"""

# =========================
# CORE FUNCTIONS
# =========================
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = Lock()

def job_append(job_id: str, line: str):
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j:
            return
        j["logs"].append(line)

def job_set(job_id: str, **kwargs):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)

def safe_project_name(name: str) -> str:
    name = (name or "").strip()
    name = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name).strip("_")
    return name or "project"

def safe_relpath(p: str) -> str:
    p = (p or "").replace("\\", "/").strip()
    p = re.sub(r"^\./+", "", p)
    if p.startswith("/") or ".." in p.split("/") or p == "":
        raise ValueError(f"Unsafe path: {p}")
    return p

def safe_project_path(rel_project: str) -> str:
    rel_project = safe_relpath(rel_project)
    abs_path = os.path.abspath(os.path.join(WORKSPACE_DIR, rel_project))
    ws = os.path.abspath(WORKSPACE_DIR)
    if not abs_path.startswith(ws + os.sep) and abs_path != ws:
        raise ValueError("Project path must be inside workspace/")
    return abs_path

def safe_validate_path(path: str) -> str:
    """Validate that an absolute path is inside WORKSPACE_DIR."""
    abs_path = os.path.abspath(path)
    ws = os.path.abspath(WORKSPACE_DIR)
    if not abs_path.startswith(ws + os.sep) and abs_path != ws:
        raise ValueError(f"Path must be inside workspace/: {path}")
    return abs_path

def run_cmd(cmd: str, cwd: str, timeout: int = 240) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out.strip()
    except subprocess.TimeoutExpired:
        return 1, "Command timed out"
    except Exception as e:
        return 1, f"Command failed: {e}"

def extract_json_object(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith("{") and text.endswith("}"):
        return text
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return m.group(0).strip() if m else ""

def llm_completion(system_prompt: str, user_prompt: str, max_tokens: int = 2200) -> str:
    prompt = f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"
    out = llm.create_completion(
        prompt=prompt,
        temperature=0.25,
        top_p=0.9,
        max_tokens=max_tokens,
        stop=["\nUser:", "\nSystem:"]
    )
    return (out["choices"][0]["text"] or "").strip()

def bootstrap_project(root: str):
    # Ruff config
    ruff_toml = os.path.join(root, "ruff.toml")
    if not os.path.exists(ruff_toml):
        with open(ruff_toml, "w", encoding="utf-8") as f:
            f.write(
                "line-length = 100\n"
                "target-version = 'py310'\n"
                "[lint]\n"
                "select = ['E', 'F', 'I']\n"
            )

    # pytest config
    pyproject = os.path.join(root, "pyproject.toml")
    if not os.path.exists(pyproject):
        with open(pyproject, "w", encoding="utf-8") as f:
            f.write(
                "[tool.pytest.ini_options]\n"
                "testpaths = ['tests']\n"
                "pythonpath = ['.']\n"
            )

def list_projects() -> List[str]:
    out = []
    for name in os.listdir(WORKSPACE_DIR):
        p = os.path.join(WORKSPACE_DIR, name)
        if os.path.isdir(p):
            out.append(name)
    out.sort()
    return out

def read_project_snapshot(project_dir: str, max_files: int = 60, max_chars_per_file: int = 9000) -> str:
    collected = []
    count = 0

    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in ALLOWED_EXT:
                continue
            rel = os.path.relpath(os.path.join(root, fn), project_dir).replace("\\", "/")
            if rel.startswith("."):
                continue

            try:
                path = os.path.join(root, fn)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except:
                continue

            if len(content) > max_chars_per_file:
                content = content[:max_chars_per_file] + "\n... [TRUNCATED] ...\n"

            collected.append(f"### FILE: {rel}\n{content}\n")
            count += 1
            if count >= max_files:
                break
        if count >= max_files:
            break

    if not collected:
        return "(Project is empty or has no readable files.)"

    return "\n".join(collected)

def write_files(project_dir: str, files: List[Dict[str, str]]):
    for f in files:
        rel = safe_relpath(f.get("path", ""))
        content = f.get("content", "")
        abs_path = os.path.abspath(os.path.join(project_dir, rel))

        # Ensure within project_dir
        pd = os.path.abspath(project_dir)
        if not abs_path.startswith(pd + os.sep) and abs_path != pd:
            raise ValueError(f"Unsafe write target: {rel}")

        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as fp:
            fp.write(content)

def run_project_checks(project_dir: str, log_cb=None) -> Dict[str, Any]:
    def log(s: str):
        if log_cb:
            log_cb(s)

    # Find .py files to compile
    py_files = []
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]
        for fn in files:
            if fn.endswith(".py"):
                rel = os.path.relpath(os.path.join(root, fn), project_dir).replace("\\", "/")
                py_files.append(rel)

    logs = []
    ok = True

    # 1) py_compile
    for rel in py_files[:120]:
        cmd = f"python -m py_compile {rel}"
        log(f"$ {cmd}")
        code, out = run_cmd(cmd, cwd=project_dir)
        if out:
            log(out)
        log(f"(exit={code})")
        logs.append(f"$ {cmd}\n{out}\n(exit={code})")
        if code != 0:
            ok = False
            return {"ok": False, "stage": "py_compile", "logs": "\n\n".join(logs)}

    # 2) pytest
    cmd = "pytest -q"
    log(f"$ {cmd}")
    code, out = run_cmd(cmd, cwd=project_dir)
    if out:
        log(out)
    log(f"(exit={code})")
    logs.append(f"$ {cmd}\n{out}\n(exit={code})")
    if code != 0:
        return {"ok": False, "stage": "pytest", "logs": "\n\n".join(logs)}

    # 3) ruff
    cmd = "ruff check ."
    log(f"$ {cmd}")
    code, out = run_cmd(cmd, cwd=project_dir)
    if out:
        log(out)
    log(f"(exit={code})")
    logs.append(f"$ {cmd}\n{out}\n(exit={code})")
    if code != 0:
        return {"ok": False, "stage": "ruff", "logs": "\n\n".join(logs)}

    return {"ok": True, "stage": "all", "logs": "\n\n".join(logs)}

def agent_build_new(task: str, project_name: str, log_cb=None) -> Dict[str, Any]:
    def log(s: str):
        if log_cb:
            log_cb(s)

    proj = safe_project_name(project_name)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder = f"{proj}_{stamp}"
    project_dir = safe_project_path(folder)
    os.makedirs(project_dir, exist_ok=True)
    bootstrap_project(project_dir)

    log(f"Project folder: workspace/{folder}")
    log("Bootstrapped configs: ruff.toml, pyproject.toml")

    last_error = ""
    iterations = []

    for i in range(1, MAX_AGENT_ITERS + 1):
        log(f"\n--- Iteration {i} (BUILD) ---")
        user_prompt = f"Build a new Python project.\nTask:\n{task}\n"
        if last_error:
            user_prompt += f"\nPrevious errors:\n{last_error[-9000:]}\nFix them.\n"

        raw = llm_completion(AGENT_BUILD_SYSTEM, user_prompt, max_tokens=2400)[:MAX_JSON_CHARS]
        js = extract_json_object(raw)
        if not js:
            log("Model output was not JSON. Retrying.")
            iterations.append({"iter": i, "status": "not_json", "raw": raw})
            last_error = "Model did not output JSON."
            continue

        try:
            spec = json.loads(js)
            if spec.get("action") != "write_files":
                raise ValueError("JSON must include action='write_files'")
            files = spec.get("files", [])
            if not isinstance(files, list) or not files:
                raise ValueError("files[] missing")

            # basic requirements
            has_src = any(str(f.get("path", "")).replace("\\", "/").startswith("src/") for f in files)
            has_tests = any(str(f.get("path", "")).replace("\\", "/").startswith("tests/") for f in files)
            if not has_src or not has_tests:
                raise ValueError("Must include at least one src/ file and one tests/ file")

            write_files(project_dir, files)
            log(f"Wrote {len(files)} files.")
        except Exception as e:
            log(f"Spec/write error: {e}")
            iterations.append({"iter": i, "status": "spec_error", "error": str(e), "raw": raw})
            last_error = f"Spec/write error: {e}"
            continue

        # Run checks
        chk = run_project_checks(project_dir, log_cb=log)
        iterations.append({"iter": i, "status": "checks_ok" if chk["ok"] else "checks_failed", "stage": chk["stage"], "logs": chk["logs"]})

        if chk["ok"]:
            log("\n✅ BUILD SUCCESS")
            return {"success": True, "project": folder, "project_dir": project_dir, "iterations": iterations}

        last_error = chk["logs"]
        log("\n❌ Build checks failed. Will try to fix next iteration.")

        # If build failed, switch to FIX prompt with snapshot + logs
        fix = agent_fix_existing(folder, "Fix errors from build logs.", last_error, log_cb=log, max_iters=1)
        iterations.append({"iter": i, "status": "auto_fix_attempted", "fix_result": fix.get("success", False)})

        if fix.get("success"):
            log("\n✅ FIX AFTER BUILD SUCCESS")
            return {"success": True, "project": folder, "project_dir": project_dir, "iterations": iterations}

        last_error = fix.get("last_logs", last_error)

    log("\n❌ BUILD FAILED after max iterations.")
    return {"success": False, "project": folder, "project_dir": project_dir, "iterations": iterations}

def agent_fix_existing(project: str, instruction: str, last_logs: str, log_cb=None, max_iters: int = MAX_AGENT_ITERS) -> Dict[str, Any]:
    def log(s: str):
        if log_cb:
            log_cb(s)

    project_dir = safe_project_path(project)
    if not os.path.isdir(project_dir):
        raise FileNotFoundError("Project folder not found in workspace/")

    bootstrap_project(project_dir)

    log(f"Connected project: workspace/{project}")
    
    # 🧠 RECALL: Check if we have seen this error before
    past_tips = agent_memory.recall(last_logs)
    if past_tips:
        log(f"\n🧠 I remember solving similar errors:\n{past_tips}\n")

    iterations = []
    last_error = last_logs or ""

    for i in range(1, max_iters + 1):
        log(f"\n--- Iteration {i} (FIX) ---")

        snapshot = read_project_snapshot(project_dir)
        
        # Inject Memory into the Prompt
        memory_context = ""
        if past_tips:
            memory_context = f"\nRelevant past solutions:\n{past_tips}\n"

        user_prompt = (
            f"Instruction:\n{instruction}\n\n"
            f"Current project snapshot:\n{snapshot}\n\n"
            f"Failing logs:\n{last_error[-12000:]}\n\n"
            f"{memory_context}"
            f"Return JSON with only the files that must be changed."
        )

        raw = llm_completion(AGENT_FIX_SYSTEM, user_prompt, max_tokens=2600)[:MAX_JSON_CHARS]
        js = extract_json_object(raw)
        if not js:
            log("Model output was not JSON. Retrying.")
            iterations.append({"iter": i, "status": "not_json", "raw": raw})
            last_error = "Model did not output JSON."
            continue

        try:
            spec = json.loads(js)
            if spec.get("action") != "write_files":
                raise ValueError("JSON must include action='write_files'")
            files = spec.get("files", [])
            if not isinstance(files, list) or not files:
                raise ValueError("files[] missing")

            write_files(project_dir, files)
            log(f"Updated {len(files)} files.")
        except Exception as e:
            log(f"Spec/write error: {e}")
            iterations.append({"iter": i, "status": "spec_error", "error": str(e), "raw": raw})
            last_error = f"Spec/write error: {e}"
            continue

        chk = run_project_checks(project_dir, log_cb=log)
        iterations.append({"iter": i, "status": "checks_ok" if chk["ok"] else "checks_failed", "stage": chk["stage"], "logs": chk["logs"]})

        if chk["ok"]:
            log("\n✅ FIX SUCCESS")
            
            # 🧠 LEARN: Save this victory to memory
            agent_memory.learn(
                error_log=last_logs, 
                task_type="fix_code", 
                solution_summary=f"Fixed logs by updating files: {[f['path'] for f in files]}"
            )
            
            return {"success": True, "project": project, "project_dir": project_dir, "iterations": iterations, "last_logs": chk["logs"]}

        last_error = chk["logs"]
        log("\n❌ Checks still failing. Continuing fix...")

    log("\n❌ FIX FAILED after max iterations.")
    return {"success": False, "project": project, "project_dir": project_dir, "iterations": iterations, "last_logs": last_error}

# =========================
# NEW FUNCTION: SINGLE FILE FIX
# =========================
def agent_fix_single_file(file_path: str, error_log: str, instruction: str = "", log_cb=None) -> Dict[str, Any]:
    """Fix a single Python file based on error logs."""
    def log(s: str):
        if log_cb:
            log_cb(s)
    
    log(f"📄 Fixing single file: {file_path}")
    
    # Read the original file
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            original_content = f.read()
    except Exception as e:
        log(f"❌ Cannot read file: {e}")
        return {"success": False, "error": f"Cannot read file: {e}"}
    
    # Get file context for memory recall
    file_context = os.path.basename(file_path)
    
    # 🧠 RECALL: Check memory for similar fixes
    past_tips = agent_memory.recall(error_log, file_context)
    if past_tips:
        log(f"\n🧠 I remember similar fixes:\n{past_tips}\n")
    
    # Prepare prompt with file content and error
    snapshot = f"### FILE: {file_path}\n{original_content}"
    
    memory_context = ""
    if past_tips:
        memory_context = f"\nRelevant past solutions:\n{past_tips}\n"
    
    user_prompt = (
        f"Fix the Python file below based on these errors:\n\n"
        f"Error logs:\n{error_log[-5000:]}\n\n"
        f"{instruction}\n\n"
        f"File to fix:\n{snapshot}\n\n"
        f"{memory_context}"
        f"Return the complete fixed file content. Only change what's necessary."
    )
    
    # Get LLM response
    raw = llm_completion(AGENT_FIX_SINGLE_SYSTEM, user_prompt, max_tokens=3000)[:MAX_JSON_CHARS]
    js = extract_json_object(raw)
    
    if not js:
        log("❌ Model output was not JSON.")
        return {"success": False, "error": "Model did not output valid JSON"}
    
    try:
        spec = json.loads(js)
        if spec.get("action") != "write_files":
            raise ValueError("JSON must include action='write_files'")
        
        files = spec.get("files", [])
        if not isinstance(files, list) or not files:
            raise ValueError("files[] missing")
        
        # Verify we're only modifying the target file
        for f in files:
            file_name = os.path.basename(f.get("path", ""))
            if file_name != os.path.basename(file_path):
                log(f"⚠️ Warning: Unexpected file {file_name} in response, will still apply changes")
        
        # Write the fixed file(s)
        for f in files:
            rel_path = f.get("path", "")
            content = f.get("content", "")
            
            # Determine actual path to write
            if os.path.isabs(rel_path) or ".." in rel_path:
                # Use the original file's directory
                target_dir = os.path.dirname(file_path)
                target_path = os.path.join(target_dir, os.path.basename(rel_path))
            else:
                target_path = os.path.join(os.path.dirname(file_path), rel_path)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            
            with open(target_path, "w", encoding="utf-8") as fp:
                fp.write(content)
            
            log(f"✅ Updated: {target_path}")
        
        # 🧠 LEARN: Save to memory
        agent_memory.learn(
            error_log=error_log,
            task_type="single_file_fix",
            solution_summary=f"Fixed {os.path.basename(file_path)}: {spec.get('notes', 'No details')}",
            file_context=file_context
        )
        
        return {"success": True, "files_updated": len(files), "notes": spec.get("notes", ""), "thinking": spec.get("thinking", "")}
        
    except Exception as e:
        log(f"❌ Error processing fix: {e}")
        return {"success": False, "error": str(e)}

# =========================
# CHAT MEMORY
# =========================
CHAT_HISTORY: List[Dict[str, str]] = []

def build_chat_prompt(user_text: str) -> str:
    CHAT_HISTORY.append({"role": "user", "content": user_text})
    recent = CHAT_HISTORY[-20:]
    prompt = f"System: {CHAT_SYSTEM}\n\n"
    for m in recent:
        prompt += ("User: " if m["role"] == "user" else "Assistant: ") + m["content"] + "\n"
    prompt += "Assistant:"
    return prompt

# =========================
# FLASK APP
# =========================
app = Flask(__name__)

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/projects")
def api_projects():
    return jsonify({"projects": list_projects()})

@app.get("/api/health")
def api_health():
    model_status = "loaded" if llm and not isinstance(llm, MockLLM) else "mock"
    return jsonify({
        "ok": True,
        "model_status": model_status,
        "model_available": MODEL_PATH is not None,
        "workspace_exists": os.path.exists(WORKSPACE_DIR),
        "projects_count": len(list_projects())
    })

@app.post("/api/chat")
def api_chat():
    data = request.get_json(force=True)
    msg = (data.get("message") or "").strip()
    if not msg:
        return jsonify({"error": "Empty message"}), 400
    prompt = build_chat_prompt(msg)
    answer = llm_completion(CHAT_SYSTEM, prompt.replace("System: "+CHAT_SYSTEM+"\n\n", ""), max_tokens=450)
    CHAT_HISTORY.append({"role": "assistant", "content": answer})
    return jsonify({"answer": answer})

@app.post("/api/chat/reset")
def api_chat_reset():
    global CHAT_HISTORY
    CHAT_HISTORY = []
    return jsonify({"ok": True})

# ---------- NEW ENDPOINTS FOR SINGLE FILE FIX ----------
@app.route("/api/upload/python", methods=["POST"])
def api_upload_python():
    """Upload a Python file for fixing."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
    
    if not file.filename.endswith(".py"):
        return jsonify({"error": "Only Python (.py) files allowed"}), 400
    
    # Save the file
    filename = secure_filename(file.filename)
    upload_path = os.path.join(UPLOAD_DIR, filename)
    
    # Handle duplicate names
    counter = 1
    base_name = os.path.splitext(filename)[0]
    ext = os.path.splitext(filename)[1]
    while os.path.exists(upload_path):
        filename = f"{base_name}_{counter}{ext}"
        upload_path = os.path.join(UPLOAD_DIR, filename)
        counter += 1
    
    file.save(upload_path)
    
    return jsonify({
        "success": True,
        "filename": filename,
        "path": upload_path,
        "message": f"File uploaded successfully: {filename}"
    })

@app.route("/api/fix/single", methods=["POST"])
def api_fix_single():
    """Fix a single Python file."""
    data = request.get_json(force=True)
    
    file_path = data.get("file_path", "").strip()
    error_log = data.get("error_log", "").strip()
    instruction = data.get("instruction", "Fix the errors in this Python file.").strip()
    
    if not file_path:
        return jsonify({"error": "File path is required"}), 400
    
    if not os.path.exists(file_path):
        return jsonify({"error": f"File not found: {file_path}"}), 404
    
    if not error_log:
        # Try to run the file to get errors
        try:
            cmd = f"python -m py_compile \"{file_path}\""
            code, out = run_cmd(cmd, cwd=os.path.dirname(file_path))
            if code != 0:
                error_log = out
            else:
                # Try to import/run the file
                cmd = f"python -c \"import sys; sys.path.insert(0, '.'); exec(open('{os.path.basename(file_path)}').read())\""
                code, out = run_cmd(cmd, cwd=os.path.dirname(file_path))
                if code != 0:
                    error_log = out
        except Exception as e:
            error_log = f"Could not analyze file: {e}"
    
    # Create a job for async processing
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "running", 
            "logs": [f"=== Fixing single file: {file_path} ==="],
            "result": None, 
            "error": None
        }
    
    def worker():
        try:
            result = agent_fix_single_file(
                file_path=file_path,
                error_log=error_log,
                instruction=instruction,
                log_cb=lambda s: job_append(job_id, s)
            )
            job_set(job_id, status="done", result=result)
        except Exception as e:
            job_set(job_id, status="error", error=str(e))
    
    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"job_id": job_id})

@app.route("/api/analyze/file", methods=["POST"])
def api_analyze_file():
    """Analyze a Python file for errors."""
    data = request.get_json(force=True)
    file_path = data.get("file_path", "").strip()
    
    if not file_path:
        return jsonify({"error": "File path is required"}), 400
    
    if not os.path.exists(file_path):
        return jsonify({"error": f"File not found: {file_path}"}), 404
    
    # Run multiple checks
    results = {}
    dir_path = os.path.dirname(file_path)
    file_name = os.path.basename(file_path)
    
    # 1. Syntax check
    cmd1 = f"python -m py_compile \"{file_name}\""
    code1, out1 = run_cmd(cmd1, cwd=dir_path)
    results["syntax_check"] = {
        "ok": code1 == 0,
        "output": out1,
        "code": code1
    }
    
    # 2. Ruff check
    cmd2 = f"ruff check \"{file_name}\""
    code2, out2 = run_cmd(cmd2, cwd=dir_path)
    results["ruff_check"] = {
        "ok": code2 == 0,
        "output": out2,
        "code": code2
    }
    
    # 3. Try to import (for runtime errors)
    try:
        # Create a test import
        test_code = f"""
import sys
sys.path.insert(0, '.')
try:
    import {os.path.splitext(file_name)[0]} as test_module
    result = "Import successful"
except Exception as e:
    result = f"Import failed: {{e}}"
print(result)
"""
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as tf:
            tf.write(test_code)
            tf.flush()
            cmd3 = f"python \"{tf.name}\""
            code3, out3 = run_cmd(cmd3, cwd=dir_path)
        os.unlink(tf.name)
    except Exception as e:
        out3 = f"Could not test import: {e}"
        code3 = 1
    
    results["import_check"] = {
        "ok": code3 == 0 and "successful" in out3,
        "output": out3,
        "code": code3
    }
    
    # Check if any tests failed
    has_errors = any(not r["ok"] for r in results.values())
    
    return jsonify({
        "success": not has_errors,
        "results": results,
        "file": file_path,
        "has_errors": has_errors
    })

@app.route("/api/files/uploaded", methods=["GET"])
def api_uploaded_files():
    """List uploaded Python files."""
    files = []
    for f in os.listdir(UPLOAD_DIR):
        if f.endswith(".py"):
            full_path = os.path.join(UPLOAD_DIR, f)
            stats = os.stat(full_path)
            files.append({
                "name": f,
                "path": full_path,
                "size": stats.st_size,
                "modified": stats.st_mtime
            })
    
    return jsonify({"files": sorted(files, key=lambda x: x["modified"], reverse=True)})

# ---------- ASYNC JOBS ----------
@app.post("/api/job/build/start")
def api_job_build_start():
    data = request.get_json(force=True)
    task = (data.get("task") or "").strip()
    name = (data.get("name") or "project").strip()
    if not task:
        return jsonify({"error": "Empty task"}), 400

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "logs": ["=== Starting BUILD ==="], "result": None, "error": None}

    def worker():
        try:
            result = agent_build_new(task, name, log_cb=lambda s: job_append(job_id, s))
            job_set(job_id, status="done", result=result)
        except Exception as e:
            job_set(job_id, status="error", error=str(e))

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"job_id": job_id})

@app.post("/api/job/fix/start")
def api_job_fix_start():
    data = request.get_json(force=True)
    project = (data.get("project") or "").strip()
    instruction = (data.get("instruction") or "Fix the failing checks.").strip()
    if not project:
        return jsonify({"error": "Choose a project in workspace/"}), 400

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "logs": [f"=== Starting FIX for workspace/{project} ==="], "result": None, "error": None}

    def worker():
        try:
            # First run checks to get current failing logs
            project_dir = safe_project_path(project)
            chk = run_project_checks(project_dir, log_cb=lambda s: job_append(job_id, s))
            if chk["ok"]:
                job_append(job_id, "✅ No issues found. Checks already pass.")
                job_set(job_id, status="done", result={"success": True, "project": project, "project_dir": project_dir, "iterations": [], "last_logs": chk["logs"]})
                return

            result = agent_fix_existing(project, instruction, chk["logs"], log_cb=lambda s: job_append(job_id, s))
            job_set(job_id, status="done", result=result)
        except Exception as e:
            job_set(job_id, status="error", error=str(e))

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"job_id": job_id})

@app.post("/api/job/check/start")
def api_job_check_start():
    data = request.get_json(force=True)
    project = (data.get("project") or "").strip()
    if not project:
        return jsonify({"error": "Choose a project in workspace/"}), 400

    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "logs": [f"=== Starting CHECK for workspace/{project} ==="], "result": None, "error": None}

    def worker():
        try:
            project_dir = safe_project_path(project)
            chk = run_project_checks(project_dir, log_cb=lambda s: job_append(job_id, s))
            job_set(job_id, status="done", result={"success": chk["ok"], "stage": chk["stage"], "logs": chk["logs"], "project": project, "project_dir": project_dir})
        except Exception as e:
            job_set(job_id, status="error", error=str(e))

    threading.Thread(target=worker, daemon=True).start()
    return jsonify({"job_id": job_id})

@app.get("/api/job/status/<job_id>")
def api_job_status(job_id: str):
    with JOBS_LOCK:
        j = JOBS.get(job_id)
        if not j:
            return jsonify({"error": "job not found"}), 404
        return jsonify(j)

@app.route("/api/setup/check", methods=["GET"])
def setup_check():
    """Check system setup"""
    issues = []
    warnings = []
    
    # Check Python
    try:
        import sys
        python_version = sys.version.split()[0]
        if tuple(map(int, python_version.split('.')[:2])) < (3, 8):
            issues.append(f"Python version {python_version} is too old. Need 3.8+")
        else:
            warnings.append(f"✅ Python {python_version}")
    except:
        issues.append("Cannot determine Python version")
    
    # Check pip packages
    try:
        import llama_cpp
        warnings.append("✅ llama-cpp-python installed")
    except ImportError:
        issues.append("llama-cpp-python not installed. Run: pip install llama-cpp-python")
    
    # Check model file
    if MODEL_PATH and os.path.exists(MODEL_PATH):
        warnings.append(f"✅ Model file found: {os.path.basename(MODEL_PATH)}")
    else:
        issues.append("No GGUF model file found. Download a model and place it in the app directory.")
    
    # Check workspace
    if os.path.exists(WORKSPACE_DIR):
        warnings.append(f"✅ Workspace directory exists")
    else:
        issues.append("Workspace directory not found")
    
    return jsonify({
        "ok": len(issues) == 0,
        "issues": issues,
        "warnings": warnings,
        "model_path": MODEL_PATH,
        "workspace": WORKSPACE_DIR
    })

@app.route("/api/file/content", methods=["GET"])
def api_file_content():
    """Get content of a file."""
    file_path = request.args.get("file_path", "").strip()
    if not file_path:
        return jsonify({"error": "file_path required"}), 400

    try:
        # Validate path
        safe_path = safe_validate_path(file_path)

        if not os.path.exists(safe_path):
            return jsonify({"error": "File not found"}), 404

        with open(safe_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        return jsonify({"content": content, "path": safe_path})
    except ValueError as e:
        return jsonify({"error": str(e)}), 403
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/file/save", methods=["POST"])
def api_file_save():
    """Save content to a file."""
    data = request.get_json(force=True)
    file_path = data.get("file_path", "").strip()
    content = data.get("content", "")

    if not file_path:
        return jsonify({"error": "file_path required"}), 400

    try:
        # Validate path
        safe_path = safe_validate_path(file_path)

        # Ensure directory exists
        os.makedirs(os.path.dirname(safe_path), exist_ok=True)

        with open(safe_path, "w", encoding="utf-8") as f:
            f.write(content)

        return jsonify({"success": True, "path": safe_path})
    except ValueError as e:
        return jsonify({"error": str(e)}), 403
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n" + "="*60)
    print("Smart Coding Agent Starting...")
    print("="*60)
    print(f"Model path: {MODEL_PATH}")
    print(f"Workspace: {WORKSPACE_DIR}")
    print(f"Upload directory: {UPLOAD_DIR}")
    print(f"LLM Available: {llm is not None}")
    if isinstance(llm, MockLLM):
        print("⚠️ Running in MOCK MODE (no real AI)")
        print("To enable AI, download a GGUF model and place it in the app directory")
    print("="*60)
    print("Open your browser to: http://127.0.0.1:5000")
    print("Check setup at: http://127.0.0.1:5000/api/setup/check")
    print("="*60 + "\n")
    
    # Fix for Windows Error 6 (The handle is invalid) in some environments
    import sys
    if sys.platform.startswith("win"):
        try:
            from flask import cli
            cli.show_server_banner = lambda *args: None
        except ImportError:
            pass

    # CRITICAL FIX: use_reloader=False prevents Windows Error 6
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
