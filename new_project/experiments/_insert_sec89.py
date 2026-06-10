import json
from pathlib import Path

T1 = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9dd30a62-015c-4fa7-9019-94282f6d3b96"
    r"\9dd30a62-015c-4fa7-9019-94282f6d3b96.jsonl"
)
VAULT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole")
EXP = Path(__file__).resolve().parent

content = (VAULT / "REPORT.md").read_text(encoding="utf-8")

# Collect all ApplyPatch updates for REPORT from T1
for line in T1.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    for part in obj.get("message", {}).get("content", []):
        if not isinstance(part, dict) or part.get("name") != "ApplyPatch":
            continue
        patch = part.get("input", "")
        if "REPORT.md" not in patch or "*** Update File:" not in patch:
            continue
        if "## 8." not in patch and "## 9." not in patch and "8.16" not in patch:
            continue
        # apply hunks manually
        import re
        for m in re.finditer(
            r"-((?:\n-[^\n]*)+)\n\+((?:\n\+[^\n]*)+)",
            patch.replace("\\n", "\n"),
        ):
            old = "\n".join(l[1:] for l in m.group(1).splitlines() if l.startswith("-"))
            new = "\n".join(l[1:] for l in m.group(2).splitlines() if l.startswith("+"))
            if old and old in content:
                content = content.replace(old, new, 1)

# Insert §9 if missing
if "## 9." not in content:
    sec9 = """
## 9. Зависимости всех параметров от входного тока

Полный прогон: `current_sweep_20260602_125230` (2026-06-02T12:52:31.770743).

Детальный отчёт: [CURRENT_DEPENDENCIES_REPORT.md](CURRENT_DEPENDENCIES_REPORT.md)

Данные: [runs/current_sweep_20260602_125230/current_sweep_results.json](runs/current_sweep_20260602_125230/current_sweep_results.json)

Графики: `figures/18_*`, `figures/19_*`, `figures/20_*`.

"""
    anchor = "## 10."
    content = content.replace(anchor, sec9.strip() + "\n\n" + anchor, 1)

for dest in (VAULT / "REPORT.md", EXP / "REPORT.md"):
    dest.write_text(content, encoding="utf-8")
print("lines", len(content.splitlines()), "has §8", "## 8." in content)
