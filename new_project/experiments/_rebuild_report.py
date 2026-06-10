"""Rebuild REPORT.md by replaying transcript patches."""
import json
import re
from pathlib import Path

TRANSCRIPT = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
VAULT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole")
EXP = Path(__file__).resolve().parent

patches = []
for line in TRANSCRIPT.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    if obj.get("role") != "assistant":
        continue
    for part in obj.get("message", {}).get("content", []):
        if not isinstance(part, dict) or part.get("name") != "StrReplace":
            continue
        inp = part.get("input")
        if not isinstance(inp, dict):
            continue
        if not str(inp.get("path", "")).replace("\\", "/").endswith("experiments/REPORT.md"):
            continue
        patches.append((inp["old_string"], inp["new_string"]))

# Bootstrap from largest patch that adds section 10
sec10_block = None
for old, new in patches:
    if "## 10. Осциллограммы" in new and len(new) > 5000:
        sec10_block = new
        break

if not sec10_block:
    raise SystemExit("section 10 patch not found")

# sec10_block = grafiki line + section 10
grafiki = "Графики: `figures/18_*`, `figures/19_*`, `figures/20_*`."
assert sec10_block.startswith(grafiki)
section_10 = sec10_block[len(grafiki) :].lstrip()

# section 11 from patch
section_11 = ""
for old, new in patches:
    if "## 11. PPO" in new:
        idx = new.find("## 11. PPO")
        section_11 = new[idx:]
        break

# Try to find bootstrap base in transcript (Write or early Read output) — use Obsidian stub era backup
# Load partial from experiments if someone saved
bootstrap = EXP / "_report_bootstrap.md"
if not bootstrap.is_file():
  # Minimal: fetch sections 1-9 from line 131 context — use regex on transcript for first "# Подробный"
    text = TRANSCRIPT.read_text(encoding="utf-8")
    m = re.search(
        r'"contents": "(# Подробный отчёт.*?)(?<!\\)"\s*,\s*"path".*?REPORT\.md"',
        text,
        re.DOTALL,
    )
    if m:
        bootstrap.write_text(
            bytes(m.group(1), "utf-8").decode("unicode_escape"), encoding="utf-8"
        )
    else:
        raise SystemExit("No bootstrap Write found; need _report_bootstrap.md")

content = bootstrap.read_text(encoding="utf-8")
# Apply all patches in order
for old, new in patches:
    if old not in content:
        continue
    content = content.replace(old, new, 1)

# Fix section order: 9, 10, 11
if "## 11." in content and "## 10." in content:
    if content.find("## 11.") < content.find("## 10."):
        # move section 11 after section 10
        i11 = content.find("## 11. PPO")
        i10 = content.find("## 10. Осциллограммы")
        if i11 < i10:
            s11_end = content.find("\n## ", i11 + 5)
            if s11_end == -1:
                s11_end = len(content)
            else:
                # find next section after 11 - might be none
                pass
            block11 = content[i11:s11_end]
            rest = content[:i11] + content[s11_end:]
            # remove block11 from rest and append after section 10
            rest2 = rest.replace(block11, "", 1)
            i10_end = rest2.find("\n## 11.")  # might not exist
            if i10_end == -1:
                content = rest2.rstrip() + "\n\n" + block11.strip() + "\n"
            else:
                content = rest2[:i10_end] + "\n\n" + block11.strip() + "\n" + rest2[i10_end:]

for dest in (VAULT / "REPORT.md", EXP / "REPORT.md"):
    dest.write_text(content, encoding="utf-8")
print("written", len(content), "lines", len(content.splitlines()))
