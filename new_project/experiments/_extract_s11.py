import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
    if "## 11. PPO" not in line:
        continue
    obj = json.loads(line)
    for part in obj["message"]["content"]:
        if part.get("name") == "StrReplace":
            inp = part["input"]
            if "## 11. PPO" in inp.get("new_string", ""):
                Path("_patch.json").write_text(json.dumps(inp, ensure_ascii=False, indent=2), encoding="utf-8")
                print("old len", len(inp["old_string"]))
                print("new len", len(inp["new_string"]))
                Path("_section11_only.md").write_text(
                    inp["new_string"].split("## 11. PPO", 1)[1], encoding="utf-8"
                )
