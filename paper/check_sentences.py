"""Flag sentences with 20+ words and common passive-voice or past-tense patterns in paper.md."""
import re, sys
t = open(sys.argv[1] if len(sys.argv) > 1 else "paper.md").read()
t = t.split("# Code and data availability")[0]
t = re.sub(r"^(title|author|date):.*$", " ", t, flags=re.M)
t = t.replace("abstract: |", " ").replace("---", " ")
body = re.sub(r"\$\$.*?\$\$", " ", t, flags=re.S)             # display math
body = re.sub(r"^\|.*$", " ", body, flags=re.M)                # table rows
body = re.sub(r"^: .*$", " ", body, flags=re.M)               # table captions handled separately
body = re.sub(r"\$[^$]*\$", "X", body)                         # inline math = one word
body = re.sub(r"\[@[^\]]*\]", "", body)
body = re.sub(r"\{#[^}]*\}|\{width[^}]*\}", "", body)
body = re.sub(r"[*_]{1,2}", "", body)
sents = re.split(r"(?<=[.!?])\s+|\n\s*\n|\n\s*[-0-9]+\.?\s+", body)
bad = 0
PASSIVE = re.compile(r"\b(is|are|was|were|be|been|being)\s+(\w+ed|chosen|given|shown|run|fit|made|set|seen|held|built|found|drawn)\b", re.I)
PAST = re.compile(r"\b(we|the method|it)\s+(\w+ed|ran|fit|found|chose|took|used|held)\b", re.I)
for s in sents:
    s = " ".join(s.split())
    if not s: continue
    n = len(s.split())
    flags = []
    if n >= 20: flags.append(f"{n} words")
    if PASSIVE.search(s): flags.append("passive?")
    if PAST.search(s) and not re.search(r"\b(we|it) (use|fit|find|run)\b", s): flags.append("past?")
    if flags:
        bad += 1; print(f"[{', '.join(flags)}] {s}")
print("flagged:", bad)
