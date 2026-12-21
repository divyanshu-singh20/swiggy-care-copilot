"""Part D: prompt builder and a deterministic mock LLM (no network, no API key).

build_prompt(query, chunks, history) -> one prompt string with labelled sections
mock_llm(prompt) -> answer built only from the first Context chunk, ending with its source tag
"""
import os
import re

SYSTEM_PROMPT_FILE = os.path.join("prompts", "system_prompt.md")
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "CONTEXT_STATUS: INSUFFICIENT"
MAX_WORDS = 80
SECTION_ORDER = ["Goal", "Context", "Constraint", "Format", "Example"]
_STOP = set("a an the is are was were be been do does did i my me you your it its of to in on for and or but "
            "what how when where which who can will would should could any get got there this that with from at by "
            "about if not no so as up after before".split())


def load_system_sections(path=SYSTEM_PROMPT_FILE):
    """Read the static sections (Goal, Constraint, Format, Example) from prompts/system_prompt.md."""
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^## (\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def _chunk_line(c):
    src = c.get("source") or c.get("id")
    return f"[{src}] " + " ".join(str(c["text"]).split())


def build_prompt(query, chunks, history=None, sufficient=True):
    """Assemble the full prompt.

    chunks: list of dicts with 'text' and a source tag in 'source' (policy ID, MEMORY or a tool name) or 'id'.
    history: list of {'role', 'text'} dicts (the memory buffer view) or plain strings.
    sufficient: False marks the context as insufficient, which makes the model refuse.
    """
    s = load_system_sections()
    if sufficient and chunks:
        context = "\n".join(_chunk_line(c) for c in chunks)
    else:
        context = INSUFFICIENT
    hist = []
    for h in history or []:
        hist.append(f"{h['role']}: {h['text']}" if isinstance(h, dict) else str(h))
    sections = {"Goal": s["Goal"], "Context": context, "Constraint": s["Constraint"], "Format": s["Format"],
                "Example": s["Example"]}
    out = [f"### {name}\n{sections[name]}" for name in SECTION_ORDER]
    out.append("### History\n" + ("\n".join(hist) if hist else "(none)"))
    out.append(f"### Question\n{query}")
    return "\n\n".join(out)


def _section(prompt, name):
    m = re.search(rf"^### {name}\n(.*?)(?=^### |\Z)", prompt, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


def _words(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP}


def mock_llm(prompt):
    """Deterministic stand-in for an LLM.

    Reads only the Context section: if it is marked insufficient (or empty) returns exactly NO_POLICY;
    otherwise takes the FIRST context line, keeps its sentences that best match the question (at most two,
    in their original order, under 80 words) and ends with that line's source tag in square brackets.
    """
    context = _section(prompt, "Context")
    if not context or INSUFFICIENT in context:
        return NO_POLICY
    first = next((ln for ln in context.splitlines() if re.match(r"^\[[^\]]+\]", ln)), None)
    if first is None:
        return NO_POLICY
    tag, body = re.match(r"^\[([^\]]+)\]\s*(.*)$", first).groups()
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", body) if x.strip()]
    sents = [x for x in sents if not re.match(r"^P\d{2} - ", x)] or sents  # drop the policy heading sentence
    q = _words(_section(prompt, "Question"))
    scored = sorted(range(len(sents)), key=lambda i: (-len(q & _words(sents[i])), i))
    keep = sorted(scored[:2]) if len(sents) > 2 else list(range(len(sents)))
    answer = " ".join(sents[i] for i in keep)
    words = answer.split()
    if len(words) > MAX_WORDS - 3:
        answer = " ".join(words[:MAX_WORDS - 3]).rstrip(",;") + "..."
    return f"{answer} [{tag}]"
