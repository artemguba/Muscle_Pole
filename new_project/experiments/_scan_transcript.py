import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
n = 0
for i, line in enumerate(TRANSCRIPT.read_text(encoding="utf-8").splitlines()):
    if "REPORT.md" not in line:
        continue
    obj = json.loads(line)
    for part in obj.get("message", {}).get("content", []):
        if not isinstance(part, dict):
            continue
        if "REPORT" not in str(part):
            continue
        name = part.get("name")
        inp = part.get("input")
        if isinstance(inp, dict) and "REPORT" in str(inp.get("path", "")):
            n += 1
            print(i, name, "old" if name == "StrReplace" else "write", 
                  len(inp.get("old_string", "") or inp.get("contents", "")))

print("total", n)
