"""Prompt and context formatting. The single source of truth for how documents are
rendered, used both when budgeting tokens at build time and when running models."""

# Low-information filler, as in passkey-retrieval tests (Mohtashami & Jaggi, 2023).
FILLER_SENTENCES = [
    "The grass is green.",
    "The sky is blue.",
    "The sun is yellow.",
    "Here we go.",
    "There and back again.",
]

CONTEXT_INSTRUCTION = (
    "Answer the question using the documents below. Some documents may be irrelevant. "
    "Respond with only the answer, a short phrase copied from the documents, "
    "with no explanation."
)

CLOSED_BOOK_INSTRUCTION = (
    "Answer the question. Respond with only the answer, a short phrase, "
    "with no explanation."
)

# Prompt styles. "default" is the original run. "repeat" adds a short format reminder right
# after the question, so the instruction is next to the answer slot even at 16K tokens (the
# instruction at the top is then ~16K tokens back). Only the text after the documents
# changes, so the documents and their token budget are the same in every style.
ANSWER_REMINDER = (
    "Reply with only the answer: a few words copied from the documents, "
    "no full sentence, no explanation."
)
CLOSED_BOOK_REMINDER = "Reply with only the answer: a few words, no full sentence, no explanation."
PROMPT_STYLES = ("default", "repeat")

DOC_SEPARATOR = "\n\n"


def filler_text(num_sentences: int) -> str:
    n = len(FILLER_SENTENCES)
    return " ".join(FILLER_SENTENCES[i % n] for i in range(num_sentences))


def format_document(index: int, text: str) -> str:
    """index is 1-based."""
    return f"Document [{index}]: {text}"


def render_context(doc_texts: list[str]) -> str:
    return DOC_SEPARATOR.join(format_document(i + 1, t) for i, t in enumerate(doc_texts))


def build_prompt(question: str, doc_texts: list[str] | None, style: str = "default") -> str:
    """User-message text. Apply the model's chat template on top of this."""
    if style not in PROMPT_STYLES:
        raise ValueError(f"unknown prompt style {style!r}; expected one of {PROMPT_STYLES}")
    if not doc_texts:
        reminder = f"{CLOSED_BOOK_REMINDER}\n" if style == "repeat" else ""
        return f"{CLOSED_BOOK_INSTRUCTION}\n\nQuestion: {question}\n{reminder}Answer:"
    reminder = f"{ANSWER_REMINDER}\n" if style == "repeat" else ""
    return (
        f"{CONTEXT_INSTRUCTION}\n\n{render_context(doc_texts)}\n\n"
        f"Question: {question}\n{reminder}Answer:"
    )
