"""Prompt templates. Keep in sync with web/index.html (tests check this)."""

DEFAULT_CRITERIA = "originality, quality of writing, fit to the task, structure, voice"

JUDGE = """You are an impartial judge comparing {n} anonymous responses to the same task. \
The labels are random. Do not try to guess which model wrote which, and do not favour \
longer answers just for being longer.

# Task
{task}

# Criteria
{criteria}

# Responses
{responses}

# Instructions
Score every response from 1 to 10 on every criterion. For each response, point to its 1-3 \
strongest specific parts ("best_parts": short quotes or precise descriptions) and name its \
main weakness. Then rank the responses from best to worst.

Reply with ONLY valid JSON in exactly this shape:
{{"scores": {{"A": {{"<criterion>": 7}}}}, "best_parts": {{"A": ["..."]}}, "weaknesses": {{"A": "..."}}, "ranking": ["B", "A"]}}"""

MERGE = """Below are {n} responses to the same task, written by different writers. \
Produce ONE final version that takes the best parts of each.

# Task
{task}

# Criteria
{criteria}

# Responses
{responses}
{hints}
# Instructions
- Build a single coherent piece with one consistent voice. Do not stitch pieces together visibly.
- Prefer the strongest idea, image or phrasing wherever it appears, and drop weak or redundant material.
- Do not invent facts that appear in none of the responses.
- After the final version, add a short "Sources" list saying which response each key element came from."""

ONE_SHOT = """You will compare {n} anonymous responses to the same task, then combine their best parts.

# Task
{task}

# Criteria
{criteria}

# Responses
{responses}

# Instructions
Step 1. Judge. In a compact table, score each response 1-10 on every criterion and give one line on its strongest part and one on its weakness. The labels are random: do not guess authors and do not reward length for its own sake.
Step 2. Merge. Write ONE final version that takes the best parts of each response, in one consistent voice. Do not stitch pieces together visibly and do not invent facts that appear in none of the responses.
Step 3. Sources. List which response each key element of the final version came from."""


def format_responses(labelled):
    """labelled: list of (label, text)."""
    return "\n\n".join(f"## Response {label}\n{text.strip()}" for label, text in labelled)


def format_hints(best_parts):
    """best_parts: {label: [str]} from the judge. Returns a hints block or ''."""
    lines = []
    for label, parts in best_parts.items():
        for p in parts or []:
            lines.append(f"- Response {label}: {p}")
    if not lines:
        return ""
    return "\n# Judge's notes on the strongest parts\n" + "\n".join(lines) + "\n"
