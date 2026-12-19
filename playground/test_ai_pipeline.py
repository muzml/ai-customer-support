# %% [markdown]
# # AI Pipeline Playground
# Run each cell in Jupyter Interactive (Shift+Enter / "Run Cell"), or run the whole file with:
# `uv run python playground/test_ai_pipeline.py`
#
# Nothing here touches Gmail or writes to `events` / `tickets` / `messages` in Supabase.
# (`support_agent` only reads from the `knowledge_base` table in Supabase.)

# %% Setup path, .env, and Jupyter asyncio support
import os
import sys
from pathlib import Path

import nest_asyncio
from dotenv import load_dotenv


def _find_project_root() -> Path:
    start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    return start


ROOT = _find_project_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.chdir(ROOT)
load_dotenv(ROOT / ".env")
nest_asyncio.apply()

from app.ai.agent import write_reply  # noqa: E402
from app.ai.classifier import classify  # noqa: E402
from app.ai.decide import decide  # noqa: E402
from app.ai.rules import CUSTOMER_STEPS, resolve_issue  # noqa: E402
from app.ai.schemas import AgentReply, Classification, Decision  # noqa: E402


# %% Helper to format a question like a Gmail thread and inspect every data model
def format_question(question: str, subject: str = "Customer question") -> str:
    return f"Subject: {subject}\n\nCustomer (customer@example.com):\n{question.strip()}"


def inspect_pipeline(
    question: str,
    *,
    subject: str = "Customer question",
    has_attachments: bool = False,
) -> dict[str, object]:
    """Run the full AI pipeline for one question and print every returned Pydantic model."""
    thread = format_question(question, subject=subject)
    print("=== 1. INPUT QUESTION ===")
    print(thread)
    print(f"has_attachments={has_attachments}\n")

    classification: Classification = classify(thread)
    print("=== 2. Classification (from classifier) ===")
    print(classification.model_dump_json(indent=2), "\n")

    def escalate(reason: str, proposed_action: str | None = None) -> Decision:
        return Decision(
            action="escalate",
            section=classification.section,
            reply=classification.acknowledgement,
            reason=reason,
            proposed_action=proposed_action,
        )

    answer: AgentReply | None = None
    rule_step: str | None = None

    if has_attachments:
        decision = escalate("The email has attachments")
    elif classification.needs_human:
        decision = escalate(classification.reason)
    else:
        answer = write_reply(thread, classification.section)
        print("=== 3. AgentReply (from support_agent, includes Issue if reported) ===")
        print(answer.model_dump_json(indent=2), "\n")

        if answer.issue:
            rule_step = resolve_issue(answer.issue)
            print("=== 4. Deterministic Rule Step (from rules.resolve_issue) ===")
            print(f"step={rule_step!r} (in CUSTOMER_STEPS={rule_step in CUSTOMER_STEPS})\n")

        if answer.action == "escalate":
            decision = escalate(answer.reasoning)
        elif not answer.enough_information:
            decision = escalate("The knowledge base does not answer this")
        elif rule_step is not None and rule_step not in CUSTOMER_STEPS:
            decision = escalate(f"Next step: {rule_step}", proposed_action=rule_step)
        elif answer.promises_an_action:
            decision = escalate("The reply promises an action")
        else:
            decision = Decision(
                action="reply",
                section=classification.section,
                reply=answer.reply,
                reason=answer.reasoning,
            )

    print("=== 5. Final Decision (what pipeline.py acts on) ===")
    print(decision.model_dump_json(indent=2), "\n")

    return {
        "classification": classification,
        "agent_reply": answer,
        "issue": answer.issue if answer else None,
        "rule_step": rule_step,
        "decision": decision,
    }


# %% Put your question here and run this cell
SUBJECT = "Paddle board losing air"
QUESTION = """
Hi, I bought the 11' All-round paddle board 20 days ago and it loses about 4 PSI overnight.
What should I do?
"""
HAS_ATTACHMENTS = False

result = inspect_pipeline(QUESTION, subject=SUBJECT, has_attachments=HAS_ATTACHMENTS)

# %% (Optional) Call app.ai.decide.decide() directly on a formatted thread
# direct_decision = decide(format_question(QUESTION, subject=SUBJECT), has_attachments=HAS_ATTACHMENTS)
# print(direct_decision.model_dump_json(indent=2))
