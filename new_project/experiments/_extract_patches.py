import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
EXP = Path(__file__).resolve().parent
patches = []
for i, line in enumerate(TRANSCRIPT.read_text(encoding="utf-8").splitlines()):
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    for part in obj.get("message", {}).get("content", []):
        if not isinstance(part, dict) or part.get("name") != "StrReplace":
            continue
        inp = part.get("input")
        if not isinstance(inp, dict):
            continue
        if "experiments/REPORT.md" not in str(inp.get("path", "")).replace("\\", "/"):
            continue
        patches.append((i, inp["old_string"], inp["new_string"]))

for i, old, new in patches:
    if "## 10." in new and len(new) > 5000:
        (EXP / "_patch_sec10.txt").write_text(new, encoding="utf-8")
        print("sec10 line", i, len(new))
    if "## 11. PPO" in new:
        (EXP / "_patch_sec11.txt").write_text(new, encoding="utf-8")
        print("sec11 line", i, len(new))

print("total patches", len(patches))
