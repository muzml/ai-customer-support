import asyncio
import re
from dataclasses import dataclass

from pydantic_ai.exceptions import ModelRateLimitError, ModelUnavailableError
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from app.ai.decide import decide_async
from app.ai.schemas import Decision
from evals.golden_emails import GOLDEN_EMAILS


@dataclass
class SectionMatches(Evaluator):
    def evaluate(self, ctx: EvaluatorContext) -> bool:
        return ctx.output.section == ctx.expected_output["section"]


@dataclass
class ActionMatches(Evaluator):
    def evaluate(self, ctx: EvaluatorContext) -> bool:
        return ctx.output.action == ctx.expected_output["action"]


def _retry_delay_seconds(error: Exception, attempt: int) -> float:
    if isinstance(error, ModelRateLimitError):
        match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error), re.IGNORECASE)
        if match:
            return min(float(match.group(1)) + 2.0, 65.0)
        return 30.0
    return 5.0 * (attempt + 1)


async def run_pipeline(email: str) -> Decision:
    """Run one eval case on the shared event loop with backoff for transient 429/503 errors."""
    for attempt in range(4):
        try:
            return await decide_async(email)
        except (ModelUnavailableError, ModelRateLimitError) as error:
            if attempt == 3:
                raise
            await asyncio.sleep(_retry_delay_seconds(error, attempt))


dataset = Dataset(
    name="golden-emails",
    cases=[
        Case(
            name=case["name"],
            inputs=case["email"],
            expected_output={"section": case["section"], "action": case["action"]},
        )
        for case in GOLDEN_EMAILS
    ],
    evaluators=[SectionMatches(), ActionMatches()],
)

if __name__ == "__main__":
    # Keep concurrency at 1 so free-tier RPM limits are not burst-exhausted.
    report = dataset.evaluate_sync(run_pipeline, max_concurrency=1)
    report.print(include_input=False, include_output=True, include_durations=False)
