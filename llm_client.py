"""
LLM client abstraction layer with ENV toggle.

ENV=local  → Ollama (Minimax 2.7) at http://localhost:11434
ENV=prod   → Google Gemini 2.0 via google.genai SDK

Both paths return the same normalized shape:
    {
        "content": str,                     # text response
        "tool_calls": list[dict] | None     # parsed tool calls, if any
    }

Tool call shape (OpenAI-compatible):
    {
        "name": "tool_name",
        "arguments": {"arg1": "value1", ...}
    }
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------

ENV = os.getenv("ENV", "local").strip().lower()
IS_LOCAL = ENV == "local"
IS_PROD = ENV == "prod"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class LLMError(Exception):
    """Raised when the LLM provider returns an error."""
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Tool schema conversion helpers
# ---------------------------------------------------------------------------

def _to_ollama_tools(tools: list[dict]) -> str:
    """
    Convert OpenAI-compatible tool schemas to a formatted string
    embedded in the system prompt for Ollama (which doesn't natively
    support tool_calls in generate endpoints).
    """
    lines = ["\n### AVAILABLE TOOLS"]
    for tool in tools:
        func = tool.get("function", {})
        name = func.get("name", "unknown")
        desc = func.get("description", "")
        params = func.get("parameters", {})
        props = params.get("properties", {})
        required = params.get("required", [])

        lines.append(f"\n## Tool: {name}")
        lines.append(f"Description: {desc}")
        if props:
            lines.append("Parameters:")
            for pname, pschema in props.items():
                ptype = pschema.get("type", "string")
                pdesc = pschema.get("description", "")
                required_mark = " (required)" if pname in required else ""
                lines.append(f"  - {pname}: {ptype}{required_mark} — {pdesc}")

    return "\n".join(lines)


def _to_gemini_tools(tools: list[dict]) -> list[dict]:
    """
    Convert OpenAI-compatible tool schemas to Gemini-compatible format.
    Gemini expects { name: ..., description: ..., parameters: ... }
    without the outer 'function' wrapper.
    """
    gemini_tools = []
    for tool in tools:
        func = tool.get("function", {})
        gemini_tools.append({
            "name": func.get("name"),
            "description": func.get("description"),
            "parameters": func.get("parameters"),
        })
    return gemini_tools


# ---------------------------------------------------------------------------
# Response parsing helpers
# ---------------------------------------------------------------------------

def _parse_ollama_tool_calls(text: str) -> list[dict] | None:
    """
    Extract tool calls from Ollama response text.

    Ollama is guided to emit calls in a structured block like:
        TOOL_CALL:
        name: get_customer
        arguments: {"email": "alice@example.com"}
    """
    tool_calls = []
    pattern = re.compile(
        r"TOOL_CALL:\s*\n\s*name:\s*(\w+)\s*\n\s*arguments:\s*(\{.*?\})",
        re.DOTALL,
    )
    for match in pattern.finditer(text):
        name = match.group(1)
        try:
            arguments = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        tool_calls.append({"name": name, "arguments": arguments})
    return tool_calls if tool_calls else None


def _parse_gemini_tool_calls(parts: list[dict]) -> list[dict] | None:
    """
    Extract tool calls from Gemini response parts.
    Gemini returns function calls as parts with function_call data.
    """
    tool_calls = []
    for part in parts:
        if "function_call" in part:
            fc = part["function_call"]
            name = fc.get("name", "")
            args = fc.get("args", {})
            tool_calls.append({"name": name, "arguments": args})
    return tool_calls if tool_calls else None


# ---------------------------------------------------------------------------
# Ollama implementation (local)
# ---------------------------------------------------------------------------

def _ollama_request(prompt: str, tools: list[dict] | None = None) -> dict:
    """
    Send a generate request to local Ollama (Minimax 2.7).

    Ollama generate endpoint: POST http://localhost:11434/api/generate
    """
    tool_block = ""
    if tools:
        tool_block = _to_ollama_tools(tools)
        # Prepend tool instructions to the prompt
        system_guidance = (
            "You are a helpful customer support agent. When you need to look up "
            "information or perform an action, use the tools listed below.\n"
            "If using a tool, output ONLY the following structured block (no other text):\n"
            "TOOL_CALL:\n"
            "name: <tool_name>\n"
            "arguments: <JSON arguments>\n\n"
            f"{tool_block}\n\n"
            "If no tool is needed, respond normally.\n\n"
        )
        full_prompt = system_guidance + f"\nCustomer query:\n{prompt}"
    else:
        full_prompt = prompt

    payload = json.dumps({
        "model": "minimax-2.7",
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise LLMError(f"Ollama request failed: {e}", status_code=None)

    text = data.get("response", "")

    # Extract content before any tool call block
    content = re.split(r"TOOL_CALL:\s*\n", text, maxsplit=1)[0].strip()

    tool_calls = _parse_ollama_tool_calls(text)

    return {"content": content, "tool_calls": tool_calls}


# ---------------------------------------------------------------------------
# Gemini 2.0 implementation (prod)
# ---------------------------------------------------------------------------

def _gemini_request(prompt: str, tools: list[dict] | None = None) -> dict:
    """
    Send a generate request to Gemini 2.0 via Google GenAI SDK.
    The GEMINI_API_KEY environment variable must be set.
    """
    try:
        from google import genai
    except ImportError:
        raise LLMError(
            "google-genai SDK not installed. Run: pip install google-genai"
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise LLMError(
            "GEMINI_API_KEY environment variable is not set. "
            "Copy .env.example to .env and add your API key."
        )

    client = genai.Client(api_key=api_key)

    gemini_tools = None
    if tools:
        gemini_tools = _to_gemini_tools(tools)

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[{"role": "user", "parts": [{"text": prompt}]}],
        tools=gemini_tools,
    )

    # Extract text content
    content_parts = []
    tool_calls = None
    for part in response.parts:
        if hasattr(part, "text") and part.text:
            content_parts.append(part.text)
        elif hasattr(part, "function_call") and part.function_call:
            # Gemini function call format
            fc = part.function_call
            name = fc.name or ""
            args = dict(fc.args) if fc.args else {}
            if tool_calls is None:
                tool_calls = []
            tool_calls.append({"name": name, "arguments": args})

    content = "\n".join(content_parts) if content_parts else ""

    return {"content": content, "tool_calls": tool_calls}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_response(prompt: str, tools: list[dict] | None = None) -> dict:
    """
    Get an LLM response with optional tool calls.

    Routes to Ollama (local) or Gemini 2.0 (prod) based on ENV variable.

    Returns:
        {
            "content": str,                      # text response
            "tool_calls": list[dict] | None      # [{"name": "...", "arguments": {...}}]
        }

    Raises:
        LLMError: If the provider returns an error.
        ValueError: If ENV is not recognized.
    """
    if IS_LOCAL:
        return _ollama_request(prompt, tools)
    elif IS_PROD:
        return _gemini_request(prompt, tools)
    else:
        raise ValueError(f"Unknown ENV value '{ENV}'. Must be 'local' or 'prod'.")


def execute_tool_call(tool_call: dict) -> Any:
    """
    Execute a single tool call parsed from the LLM response.

    Args:
        tool_call: {"name": "tool_name", "arguments": {...}}

    Returns:
        The tool's return value (dict, str, etc.)

    Raises:
        ValueError: If the tool name is unknown.
    """
    from tools import TOOL_REGISTRY, ToolExecutionError

    name = tool_call.get("name")
    arguments = tool_call.get("arguments", {})

    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")

    try:
        result = TOOL_REGISTRY[name](**arguments)
        return result
    except ToolExecutionError:
        raise
    except Exception as e:
        raise ToolExecutionError(f"Tool '{name}' failed: {e}", code=500)
