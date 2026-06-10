import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
lines = TRANSCRIPT.read_text(encoding="utf-8").splitlines()
for idx in [99, 130, 131, 270]:
    obj = json.loads(lines[idx])
    content = None
    for part in obj["message"]["content"]:
        if part.get("name") == "StrReplace" and isinstance(part.get("input"), dict):
            inp = part["input"]
            if "REPORT.md" not in inp.get("path", ""):
                continue
            old, new = inp["old_string"], inp["new_string"]
            if content is None:
                # guess: first replace might work if we had prior state
                pass
            print(f"--- line {idx} --- old {len(old)} new {len(new)}")
            if len(new) > 2000:
                Path(f"_report_patch_{idx}.md").write_text(new, encoding="utf-8")
