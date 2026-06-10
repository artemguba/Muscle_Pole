"""Replay all REPORT.md edits from agent transcript."""
import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
VAULT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole")
EXP = Path(__file__).resolve().parent

content = None
ops = 0

for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    if obj.get("role") != "assistant":
        continue
    for part in obj.get("message", {}).get("content", []):
        if not isinstance(part, dict) or part.get("type") != "tool_use":
            continue
        name = part.get("name")
        inp = part.get("input") or {}
        if not isinstance(inp, dict):
            continue
        path = str(inp.get("path", "")).replace("\\", "/")
        if not path.endswith("experiments/REPORT.md"):
            continue
        if name == "Write":
            content = inp.get("contents", "")
            ops += 1
        elif name == "StrReplace":
            old, new = inp.get("old_string"), inp.get("new_string")
            if content is None:
                continue
            if old not in content:
                print("WARN: patch not found:", repr(old[:80]))
                continue
            content = content.replace(old, new, 1)
            ops += 1

print("ops", ops, "len", len(content or ""))
if content and len(content) > 10000:
    for dest in (VAULT / "REPORT.md", EXP / "REPORT.md"):
        dest.write_text(content, encoding="utf-8")
        print("written", dest, "lines", len(content.splitlines()))
else:
    print("FAILED: content too short")
