# BFCL Tool Calling: Root Cause Analysis & Fix for xLAM-2, Hammer2.1, Arch-Agent

## Executive Summary

All four failing models score 0% on tool calls through llama.cpp because:
1. Their GGUF chat templates use output formats (JSON arrays, markdown code blocks)
   that llama.cpp's auto-parser cannot recognize as tool calls
2. Overriding the template with Qwen2.5's XML tag format changes the system prompt
   but does NOT change the model's fine-tuned output behavior
3. llama.cpp lacks a dedicated xLAM/Hammer output parser (unlike vLLM which has
   `--tool-call-parser xlam`)

**Bottom line**: Template override alone is INSUFFICIENT for Hammer2.1 and xLAM-2.
The models output JSON arrays in markdown code blocks, not XML tags. The fix requires
either a custom parser in llama.cpp, or client-side post-processing.

Arch-Agent-1.5B may work with template override alone since its original HF model
uses XML tags natively -- the GGUF just has a missing template.

## Root Cause (Verified by Testing)

### How llama.cpp detects tool-call format (build 0.5.0-dev, commit 84e76d8)

This build uses a **differential autoparser** system:
1. `common_chat_try_specialized_template()` checks for known template signatures
2. Falls through to the differential autoparser which renders the template with/without
   tool_calls, diffs the output, and auto-generates a PEG parser from detected markers
3. The PEG parser parses the MODEL'S OUTPUT to extract tool_calls
4. If the model's output doesn't match the expected format, tool_calls will be empty

### Critical issue: Template controls prompt, but model controls output

The template override changes what the model SEES (system prompt with XML tag
instructions), but the model's OUTPUT format is determined by its fine-tuning.
Verified by testing Hammer2.1-3b:

- With Qwen2.5 template override: System prompt correctly instructs XML tag format.
  Model outputs markdown code blocks with JSON array, NOT XML tags. tool_calls=None.
- With its own native template: Same output format. tool_calls=None.
- With tool_choice=required: Server crashed (grammar constraint incompatible).

### GGUF Metadata Analysis

| Model | Chat Template in GGUF | Renders tool_calls? | Model output format | llama.cpp detects? |
|---|---|---|---|---|
| Hammer2.1-3b | Custom ChatML (2339 chars) | NO | Markdown code blocks with JSON array | NO |
| xLAM-2-3b-fc-r | Custom ChatML (2697 chars) | Partial (JSON array, no tags) | Plain JSON array | NO |
| xLAM-2-1b-fc-r | Same as 3b | Same | Same | NO |
| Arch-Agent-1.5B | MISSING (no chat_template) | N/A | XML tags (Qwen2.5 native) | NO (no template) |
| Ternary-Bonsai-8B (works) | Standard Qwen2.5 (4063 chars) | YES (proper tags) | XML tags | YES |

### vLLM has a dedicated xLAM parser; llama.cpp does not

vLLM PR #17148 added an `xlam` tool parser that handles ALL xLAM/Hammer output formats:
1. Direct JSON arrays: [{...}]
2. Thinking tags containing JSON arrays
3. Code blocks: ```json ... ``` (Hammer2.1 format!)
4. Tool call tags: [TOOL_CALLS] or <tool_call>...</tool_call> tags

llama.cpp has NO equivalent -- it relies entirely on the template-based autoparser
which cannot handle these output styles.

## Solutions

### Solution 1: Template override + client-side post-processing (RECOMMENDED)

Use the Qwen2.5 template override to get proper tool definitions in the prompt, then
post-process the model's text output on the client side to extract tool calls.

**Server launch commands:**
```bash
LLAMA_SERVER=/home/walker/llama.cpp/build/bin/llama-server
TEMPLATE=/home/walker/projects/bfcl-jetson-test/templates/qwen25-tool-use.jinja

# Hammer2.1-3b
$LLAMA_SERVER --jinja -m models/Hammer2.1-3b.Q8_0.gguf \
  --chat-template-file $TEMPLATE -ngl 99 -c 4096 --port 8080

# xLAM-2-3b-fc-r
$LLAMA_SERVER --jinja -m models/xLAM-2-3B-fc-r-Q8_0.gguf \
  --chat-template-file $TEMPLATE -ngl 99 -c 4096 --port 8080

# xLAM-2-1b-fc-r
$LLAMA_SERVER --jinja -m models/xLAM-2-1B-fc-r-Q8_0.gguf \
  --chat-template-file $TEMPLATE -ngl 99 -c 4096 --port 8080

# Arch-Agent-1.5B (this one may work without post-processing)
$LLAMA_SERVER --jinja -m models/Arch-Agent-1.5B-q8_0.gguf \
  --chat-template-file $TEMPLATE -ngl 99 -c 4096 --port 8080
```

**Client-side post-processing** (Python pseudocode):
```python
import json, re

def extract_tool_calls_from_content(content):
    """Extract tool calls from JSON array or code block output."""
    stripped = content.strip()

    # Try direct JSON array
    if stripped.startswith('['):
        try:
            calls = json.loads(stripped)
            if isinstance(calls, list) and all('name' in c for c in calls):
                return [{'type': 'function', 'function': {
                    'name': c['name'],
                    'arguments': json.dumps(c.get('arguments', {}))
                }} for c in calls]
        except json.JSONDecodeError:
            pass

    # Try markdown code blocks
    for match in re.findall(r'```(?:json)?\s*([\s\S]*?)```', content):
        try:
            calls = json.loads(match.strip())
            if isinstance(calls, list) and all('name' in c for c in calls):
                return [{'type': 'function', 'function': {
                    'name': c['name'],
                    'arguments': json.dumps(c.get('arguments', {}))
                }} for c in calls]
        except json.JSONDecodeError:
            continue

    # Try XML tags (for Arch-Agent)
    tc_open = chr(60) + 'tool_call' + chr(62)
    tc_close = chr(60) + '/tool_call' + chr(62)
    pattern = tc_open + r'\s*(\{[\s\S]*?\})\s*' + tc_close
    matches = re.findall(pattern, content)
    if matches:
        return [{'type': 'function', 'function': {
            'name': json.loads(m)['name'],
            'arguments': json.dumps(json.loads(m).get('arguments', {}))
        }} for m in matches]

    return None  # No tool calls found
```

### Solution 2: Arch-Agent-1.5B only -- template override likely works

Arch-Agent-1.5B's original HF model uses <tool_call>/</tool_call> XML tags
(Qwen2.5 Hermes format). The GGUF just has a MISSING template (stripped by the
quantizer "Mungert"). With the Qwen2.5 template override, the model should follow
its native format and produce recognized tool calls.

### Solution 3: Custom llama.cpp parser (long-term)

Add a custom parser to llama.cpp's `common/chat.cpp` that recognizes the xLAM/Hammer
output formats (JSON arrays, code blocks). This would be similar to vLLM's xLAM tool
parser. This requires C++ development.

## Why --chat-template chatml or --tool-call-parser do NOT help

- `--chat-template chatml`: Uses a basic ChatML template with NO tool-call support.
  There is no `qwen` or `hermes` named built-in template. Must use --chat-template-file.
- `--tool-call-parser`: This flag exists in vLLM, NOT in llama.cpp. llama.cpp auto-detects
  the tool-call format from the chat template. There is no way to specify a custom parser.

## Files Created

- `templates/qwen25-tool-use.jinja` -- Standard Qwen2.5 tool-use template
- `templates/xlam2-qwen25-tool-use.jinja` -- Custom template with xLAM-2 system prompt + Qwen2.5 tool-call format
- `TOOL_CALLING_FIX.md` -- This report
- `write_report.py` -- Script that generated this report

## Test Results (Hammer2.1-3b on Jetson Orin Nano 8GB)

Tested with both the model's native template and the Qwen2.5 template override:
- Native template: Output = markdown code blocks with JSON array, tool_calls = None
- Qwen2.5 template override: Same output format, tool_calls = None
- tool_choice=required: Server crashed (grammar constraint incompatible)

This confirms that template override alone cannot fix Hammer2.1 and xLAM-2 models.
The models' fine-tuned output format is not recognized by llama.cpp's auto-parser.