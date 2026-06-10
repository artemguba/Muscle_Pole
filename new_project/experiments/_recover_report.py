"""Recover REPORT.md from agent transcript."""
import json
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
EXP = Path(__file__).resolve().parent
VAULT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole")

report_path = None
patches = []

for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    content = obj.get("message", {}).get("content", [])
    if not isinstance(content, list):
        continue
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "tool_use":
            continue
        if part.get("name") not in ("StrReplace", "Write"):
            continue
        inp = part.get("input") or {}
        path = inp.get("path", "")
        if not path.endswith("experiments/REPORT.md") and not path.endswith("experiments\\REPORT.md"):
            continue
        if part["name"] == "Write":
            report_path = inp.get("contents", "")
        else:
            patches.append((inp.get("old_string"), inp.get("new_string")))

# Replay patches on best known base: use longest Write or start from Obsidian backup in transcript Read
base = report_path or ""
for old, new in patches:
    if old is None or new is None:
        continue
    if old in base:
        base = base.replace(old, new, 1)
    elif not base and new.startswith("# "):
        pass

# If replay failed, try last patch that ends with section 11
if len(base) < 1000:
    for old, new in reversed(patches):
        if new and "## 11. PPO" in new and "Графики:" in new:
            # patch was append after "Графики: `figures/18_*`..."
            break

# Fallback: read from experiments if CURRENT exists and rebuild minimal
if len(base) < 1000:
    # Use transcript: find StrReplace where new_string contains full section 11 append
    for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
        if "## 11. PPO" not in line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for part in obj.get("message", {}).get("content", []):
            if isinstance(part, dict) and part.get("name") == "StrReplace":
                ns = (part.get("input") or {}).get("new_string", "")
                if "## 11. PPO" in ns and len(ns) > 5000:
                    # this is the big append - need old file before it
                    old_s = (part.get("input") or {}).get("old_string", "")
                    if old_s:
                        # find another line with content before section 11
                        pass

print("base length after replay:", len(base))
if base:
    out = VAULT / "REPORT.md"
    out.write_text(base, encoding="utf-8")
    (EXP / "REPORT.md").write_text(base, encoding="utf-8")
    print("written", out, "lines", len(base.splitlines()))
