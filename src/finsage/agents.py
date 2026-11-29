"""Dual-process cognitive agents: System 1 (Fast) and System 2 (Extractor-Auditor-Synthesizer)."""

from __future__ import annotations

import re

from finsage.llm import LLMClient
from finsage.prompts import (
    AUDITOR_PROMPT,
    EXTRACTOR_PROMPT,
    SYNTHESIZER_PROMPT,
    SYSTEM1_PROMPT,
)
from finsage.schemas import System2Result

IDK_PHRASES = (
    "i don't know",
    "cannot determine",
    "does not provide",
    "not available in the",
    "insufficient data",
    "does not include the",
    "not possible to determine",
    "no evidence",
    "cannot be determined from",
    "the context does not contain",
    "required data is not available",
)

LONG_FLOAT_PATTERN = re.compile(r"\b\d+\.\d{6,}\b")


def is_idk(answer_text: str) -> bool:
    """Detect whether System 1 expressed uncertainty or missing data to trigger System 2."""
    lowered = str(answer_text).lower()
    return any(phrase in lowered for phrase in IDK_PHRASES)


def format_numeric_answer(text: str) -> str:
    """Clean raw floating-point artifacts (e.g., 11.58799999 -> 11.59)."""
    return LONG_FLOAT_PATTERN.sub(lambda m: f"{float(m.group()):,.2f}", text)


def parse_verified_answer(raw_synthesizer_output: str) -> str:
    """Extract the final verified answer block from Synthesizer output."""
    for marker in ("2. Verified Answer:", "2️⃣ Verified Answer:"):
        if marker in raw_synthesizer_output:
            return raw_synthesizer_output.split(marker, 1)[1].strip()
    return raw_synthesizer_output.strip()


def run_system_1(question: str, context_text: str, llm_client: LLMClient) -> tuple[str, int, int]:
    """Execute System 1 (fast single-pass financial analyst)."""
    prompt = SYSTEM1_PROMPT.format(context_text=context_text, question=question)
    response = llm_client.invoke(prompt)
    answer = format_numeric_answer(response.content.strip())
    return answer, response.prompt_tokens, response.completion_tokens


def run_system_2(
    question: str,
    context_text: str,
    llm_client: LLMClient,
    max_retries: int = 2,
) -> System2Result:
    """Execute System 2 (Extractor -> Forensic Auditor -> Synthesizer verification loop)."""
    total_prompt_tokens = 0
    total_completion_tokens = 0
    extractor_answer = ""
    auditor_answer = ""
    auditor_feedback = "None"
    attempts_used = 0

    for attempt in range(max_retries):
        attempts_used = attempt + 1
        ext_prompt = EXTRACTOR_PROMPT.format(
            auditor_feedback=auditor_feedback,
            context_text=context_text,
            question=question,
        )
        ext_resp = llm_client.invoke(ext_prompt)
        extractor_answer = format_numeric_answer(ext_resp.content.strip())
        total_prompt_tokens += ext_resp.prompt_tokens
        total_completion_tokens += ext_resp.completion_tokens

        if "INSUFFICIENT DATA" in extractor_answer.upper():
            auditor_answer = "1. Audit Status: CLEAN\nData is truly missing."
            break

        aud_prompt = AUDITOR_PROMPT.format(
            question=question,
            context_text=context_text,
            extractor_answer=extractor_answer,
        )
        aud_resp = llm_client.invoke(aud_prompt)
        auditor_answer = aud_resp.content.strip()
        total_prompt_tokens += aud_resp.prompt_tokens
        total_completion_tokens += aud_resp.completion_tokens

        upper_audit = auditor_answer.upper()
        if "STATUS: CLEAN" in upper_audit or "STATUS: [CLEAN]" in upper_audit:
            break
        auditor_feedback = auditor_answer

    syn_prompt = SYNTHESIZER_PROMPT.format(
        question=question,
        context_text=context_text,
        extractor_answer=extractor_answer,
        auditor_answer=auditor_answer,
    )
    syn_resp = llm_client.invoke(syn_prompt)
    final_answer = format_numeric_answer(syn_resp.content.strip())
    total_prompt_tokens += syn_resp.prompt_tokens
    total_completion_tokens += syn_resp.completion_tokens

    return System2Result(
        final_answer=final_answer,
        extractor_log=extractor_answer,
        auditor_log=auditor_answer,
        loop_attempts=attempts_used,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
    )
