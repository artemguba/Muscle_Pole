"""Rebuild REPORT.md from ApplyPatch (T1) + StrReplace (T2)."""
import json
import re
from pathlib import Path

T1 = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9dd30a62-015c-4fa7-9019-94282f6d3b96"
    r"\9dd30a62-015c-4fa7-9019-94282f6d3b96.jsonl"
)
T2 = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9be3ce64-d56d-476c-893b-4b22b1679eca"
    r"\9be3ce64-d56d-476c-893b-4b22b1679eca.jsonl"
)
VAULT = Path(r"C:\Users\vvguba\OneDrive\Документы\Obsidian Vault\Muscle_Pole")
EXP = Path(__file__).resolve().parent


def apply_patch(content: str | None, patch: str) -> str | None:
    if "*** Add File:" in patch and "REPORT.md" in patch:
        lines = []
        in_add = False
        for ln in patch.splitlines():
            if "*** Add File:" in ln and "REPORT.md" in ln:
                in_add = True
                continue
            if in_add and ln.startswith("***"):
                break
            if in_add and ln.startswith("+"):
                lines.append(ln[1:])
        return "\n".join(lines) + "\n"

    if content is None or "*** Update File:" not in patch or "REPORT.md" not in patch:
        return content

    # split hunks: @@ ... @@ body
    for hunk in re.split(r"(?=\n@@)", patch):
        if "@@" not in hunk:
            continue
        body = hunk.split("@@", 2)[-1] if hunk.count("@@") >= 2 else hunk
        old_lines, new_lines = [], []
        for ln in body.splitlines():
            if ln.startswith("***"):
                break
            if ln.startswith("-") and not ln.startswith("---"):
                old_lines.append(ln[1:])
            elif ln.startswith("+") and not ln.startswith("+++"):
                new_lines.append(ln[1:])
        if old_lines:
            old, new = "\n".join(old_lines), "\n".join(new_lines)
            if old in content:
                content = content.replace(old, new, 1)
    return content


content = None
for line in T1.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    for part in obj.get("message", {}).get("content", []):
        if isinstance(part, dict) and part.get("name") == "ApplyPatch":
            content = apply_patch(content, part.get("input", ""))

for line in T2.read_text(encoding="utf-8").splitlines():
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        continue
    for part in obj.get("message", {}).get("content", []):
        if not isinstance(part, dict) or part.get("name") != "StrReplace":
            continue
        inp = part.get("input")
        if not isinstance(inp, dict) or not str(inp.get("path", "")).endswith("REPORT.md"):
            continue
        old, new = inp.get("old_string"), inp.get("new_string")
        if content and old and old in content:
            content = content.replace(old, new, 1)

# §10/§11 from saved patches if StrReplace missed (grafiki already expanded)
grafiki = "Графики: `figures/18_*`, `figures/19_*`, `figures/20_*`."
sec10_path = EXP / "_patch_sec10.txt"
if content and "## 10." not in content and sec10_path.is_file():
    sec10 = sec10_path.read_text(encoding="utf-8")
    if grafiki in content:
        content = content.replace(grafiki, sec10.strip(), 1)
    else:
        content = content.rstrip() + "\n\n" + sec10

sec11_path = EXP / "_patch_sec11.txt"
if content and "## 11." not in content and sec11_path.is_file():
    s11 = sec11_path.read_text(encoding="utf-8")
    i = s11.find("## 11.")
    if i >= 0:
        content = content.rstrip() + "\n\n" + s11[i:].strip() + "\n"

if content and content.find("## 11.") < content.find("## 10."):
    i11 = content.find("## 11.")
    j11 = content.find("\n## ", i11 + 5)
    if j11 == -1:
        j11 = len(content)
    block11 = content[i11:j11].strip()
    content = (content[:i11] + content[j11:]).replace(block11, "", 1).rstrip()
    content += "\n\n" + block11 + "\n"

if not content:
    raise SystemExit("restore failed")

for dest in (VAULT / "REPORT.md", EXP / "REPORT.md"):
    dest.write_text(content, encoding="utf-8")

heads = [l for l in content.splitlines() if l.startswith("## ")]
print("OK", len(content.splitlines()), "lines,", len(heads), "sections")
print(heads)
