#!/usr/bin/env python3
"""Planner / Coder / Tester team on smolagents, talking to the Colab-hosted Bonsai endpoint.

Setup (once):   python3 -m venv .venv && ./.venv/bin/pip install smolagents openai pytest
Run:            export TUNNEL_BASE_URL=https://xxxx.trycloudflare.com/v1   # from notebook cell 6
                export TUNNEL_KEY=tf-xxxx
                export MODEL_ID="<Model line from cell 6>"
                ./.venv/bin/python team.py

Every run copies example_project/ to workspace/ first, so reruns start from the same broken state.
All agents use native tool calling. Nothing the model writes is executed as code: the only thing that runs
is `python -m pytest` inside workspace/. File tools cannot leave workspace/.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from smolagents import OpenAIServerModel, ToolCallingAgent, tool

HERE = Path(__file__).parent.resolve()
SRC = HERE / "example_project"
WORK = HERE / "workspace"


def need(name):
    v = os.environ.get(name)
    if not v:
        sys.exit(f"Set {name} (see the header of team.py)")
    return v


BASE_URL, API_KEY, MODEL_ID = need("TUNNEL_BASE_URL"), need("TUNNEL_KEY"), need("MODEL_ID")

if WORK.exists():
    shutil.rmtree(WORK)
shutil.copytree(SRC, WORK, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))


def safe(rel: str) -> Path:
    p = (WORK / rel).resolve()
    if WORK not in p.parents and p != WORK:
        raise ValueError("path is outside the project")
    return p


@tool
def list_files(directory: str = ".") -> str:
    """List files in a project directory.

    Args:
        directory: Relative directory path inside the project, for example "." or "tests".
    """
    root = safe(directory)
    return "\n".join(sorted(str(p.relative_to(WORK)) for p in root.rglob("*")
                            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts))


@tool
def read_file(path: str) -> str:
    """Read a text file from the project.

    Args:
        path: Relative file path inside the project, for example "shopping_cart/cart.py".
    """
    return safe(path).read_text()


@tool
def write_file(path: str, content: str) -> str:
    """Replace the entire contents of a project file. Include the complete new file text.

    Args:
        path: Relative file path inside the project.
        content: Complete new contents of the file.
    """
    p = safe(path)
    p.write_text(content)
    return f"wrote {len(content)} characters to {path}"


@tool
def run_tests() -> str:
    """Run the project's test suite with pytest and return its output."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider"],
                       cwd=WORK, capture_output=True, text=True, timeout=120)
    return (r.stdout + r.stderr)[-3000:]


class TimedModel(OpenAIServerModel):
    """Prints how long each model call took and its token counts, for the speed discussion."""
    calls = 0

    def generate(self, *args, **kwargs):
        TimedModel.calls += 1
        t0 = time.time()
        out = super().generate(*args, **kwargs)
        usage = getattr(out, "token_usage", None)
        tin = getattr(usage, "input_tokens", "?")
        tout = getattr(usage, "output_tokens", "?")
        print(f"\n[model call {TimedModel.calls}: {time.time() - t0:.1f}s, prompt {tin} tok, output {tout} tok]\n")
        return out


# THINKING=on re-enables the model's long reasoning (slower, uses many tokens). Default off for agent loops.
THINKING = os.environ.get("THINKING", "off").lower() == "on"
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "1536"))
extra_body = {"chat_template_kwargs": {"enable_thinking": THINKING}}
if not THINKING:
    extra_body["reasoning_effort"] = "low"
model = TimedModel(model_id=MODEL_ID, api_base=BASE_URL, api_key=API_KEY, temperature=0.2, max_tokens=MAX_TOKENS,
                   extra_body=extra_body)
verbosity = int(os.environ.get("VERBOSITY", "1"))

SHORT_TASK = ("You are '{{name}}', a member of a small team. Your manager gave you this task:\n---\n{{task}}\n---\n"
              "Use your tools, then call final_answer with a SHORT plain-text answer: at most 8 lines, no headings, "
              "no repetition of file contents. Anything not passed to final_answer is lost.")

planner = ToolCallingAgent(
    tools=[list_files, read_file, run_tests], model=model, name="planner", max_steps=6, verbosity_level=verbosity,
    description="Reads the code and tests, runs the tests, and returns a short numbered list of the exact bugs. Never edits files.")
coder = ToolCallingAgent(
    tools=[read_file, write_file], model=model, name="coder", max_steps=6, verbosity_level=verbosity,
    description="Given a bug list, makes the smallest edits to source files. Never edits tests. Returns what it changed.")
tester = ToolCallingAgent(
    tools=[run_tests, read_file], model=model, name="tester", max_steps=5, verbosity_level=verbosity,
    description="Runs the tests and reports pass/fail counts and any remaining problems. Never fixes anything.")
lead = ToolCallingAgent(
    tools=[], model=model, managed_agents=[planner, coder, tester], name="lead", max_steps=8, verbosity_level=verbosity)

for _a in (planner, coder, tester):
    _a.prompt_templates["managed_agent"]["task"] = SHORT_TASK

TASK = (SRC / "TASK_PROMPT.md").read_text() if (SRC / "TASK_PROMPT.md").exists() else "Fix the failing tests."
TASK = ("You lead a team of three agents: planner, coder, tester. Delegate in that order and keep each task short.\n\n" + TASK)

if __name__ == "__main__":
    print(f"model={MODEL_ID}\nendpoint={BASE_URL}\nworkspace={WORK}\n")
    t0 = time.time()
    result = lead.run(TASK)
    print(f"\n=== FINAL ANSWER ({time.time() - t0:.0f}s, {TimedModel.calls} model calls) ===\n{result}")
    print("\n=== tests after the run ===")
    print(run_tests.forward() if hasattr(run_tests, "forward") else run_tests())
