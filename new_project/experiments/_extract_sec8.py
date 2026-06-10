import json
from pathlib import Path

T1 = Path(
    r"C:\Users\vvguba\.cursor\projects\c-Users-vvguba-OneDrive-CPG-Muscle-Pole"
    r"\agent-transcripts\9dd30a62-015c-4fa7-9019-94282f6d3b96"
    r"\9dd30a62-015c-4fa7-9019-94282f6d3b96.jsonl"
)
lines = T1.read_text(encoding="utf-8").splitlines()
obj = json.loads(lines[136])
patch = obj["message"]["content"][0]["input"]
# extract added lines after section 7 block
start = patch.find("+## 8.")
end = patch.find("*** End Patch")
block = patch[start:end]
out = []
for ln in block.split("\\n"):
    if ln.startswith("+"):
        out.append(ln[1:])
text = "\n".join(out)
Path("_section8.md").write_text(text, encoding="utf-8")
print(len(text.splitlines()), "lines")
