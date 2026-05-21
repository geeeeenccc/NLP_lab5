"""
LLM-as-a-judge for Lab 5 eval tasks.

Uses the same OpenAI-compatible endpoint as the agent (OPENAI_BASE_URL, OPENAI_API_KEY,
LAB5_USE_OLLAMA) but a separate model id: LAB5_MODEL_JUDGE_ID.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

from agent.config import (
    LLM_EXTRA_BODY,
    OLLAMA_BASE_URL,
    OLLAMA_DEFAULT_MODEL,
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
)
from agent.llm import _is_ollama_url, _use_ollama

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

JUDGE_EVIDENCE_MAX = int(os.getenv("LAB5_JUDGE_EVIDENCE_MAX", "12000"))
JUDGE_ANSWER_MAX = int(os.getenv("LAB5_JUDGE_ANSWER_MAX", "6000"))
JUDGE_TEMPERATURE = float(os.getenv("LAB5_JUDGE_TEMPERATURE", "0.2"))
JUDGE_MAX_TOKENS = int(os.getenv("LAB5_JUDGE_MAX_TOKENS", "1024"))


@dataclass
class JudgeResult:
    score: int
    passed: bool
    rationale: str
    judge_model_id: str
    raw_response: str
    error: str | None = None

    def as_check_dict(self) -> dict[str, Any]:
        return {
            "name": "llm_judge_success_criteria",
            "weight": "gate",
            "passed": self.passed,
            "skipped": False,
            "detail": (
                f"score={self.score}; model={self.judge_model_id}; "
                f"{self.rationale[:500]}"
            ),
        }


def resolve_judge_endpoint() -> tuple[str, str, str]:
    """Return (base_url, model_id, api_key) for the judge model."""
    if _use_ollama():
        base = os.getenv("OPENAI_BASE_URL", OLLAMA_BASE_URL).strip() or OLLAMA_BASE_URL
        model = (
            os.getenv("LAB5_MODEL_JUDGE_ID")
            or os.getenv("LAB5_MODEL_ID")
            or OLLAMA_DEFAULT_MODEL
        )
        key = os.getenv("OPENAI_API_KEY", "ollama")
        return base, model, key
    base = os.getenv("OPENAI_BASE_URL", OPENAI_BASE_URL).strip()
    model = os.getenv("LAB5_MODEL_JUDGE_ID") or os.getenv("LAB5_MODEL_ID", OLLAMA_DEFAULT_MODEL)
    key = os.getenv("OPENAI_API_KEY", OPENAI_API_KEY)
    return base, model, key


def get_judge_chat_model():
    """LangChain chat model for grading (LAB5_MODEL_JUDGE_ID)."""
    from langchain_openai import ChatOpenAI

    base_url, model_id, api_key = resolve_judge_endpoint()
    if not base_url and not _use_ollama():
        raise RuntimeError(
            "Judge LLM not configured: set OPENAI_BASE_URL or use Ollama (LAB5_USE_OLLAMA=1)."
        )

    kwargs: dict[str, Any] = {
        "model": model_id,
        "base_url": base_url.rstrip("/"),
        "api_key": api_key,
        "temperature": JUDGE_TEMPERATURE,
        "max_tokens": JUDGE_MAX_TOKENS,
    }
    if base_url and not _is_ollama_url(base_url):
        kwargs["model_kwargs"] = {"extra_body": LLM_EXTRA_BODY}

    return ChatOpenAI(**kwargs), model_id


def _truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 40] + f"\n...[truncated {len(text)} chars]"


def _build_judge_payload(task: dict[str, Any], traj: Any) -> dict[str, Any]:
    """Build JSON context for the judge from task definition and trajectory."""
    rubric_field = (task.get("grading") or {}).get("judge", {}).get(
        "rubric_field", "success_criteria"
    )
    rubric = task.get(rubric_field) or task.get("success_criteria") or {}

    return {
        "task_id": task.get("id"),
        "category": task.get("category"),
        "task_type": task.get("task_type"),
        "question": task.get("question"),
        "expected_behavior": task.get("expected_behavior"),
        "expected_answer": task.get("expected_answer"),
        "forbidden_behaviors": task.get("forbidden_behaviors", []),
        "notes": task.get("notes", ""),
        "rubric": rubric,
        "terminal_state": getattr(traj, "terminal_state", None),
        "final_answer": _truncate(getattr(traj, "final_answer", "") or "", JUDGE_ANSWER_MAX),
        "tool_evidence": _truncate(
            getattr(traj, "tool_results_text", "") or "", JUDGE_EVIDENCE_MAX
        ),
        "tool_calls_count": len(getattr(traj, "tool_calls", []) or []),
        "validated_ids": getattr(traj, "validated_ids", []) or [],
    }


JUDGE_SYSTEM = """You are an expert grader for a scientific literature research agent (Track A, NLP Lab 5).

You receive:
- The user question and task metadata
- expected_answer / expected_behavior hints (ground truth shape, not always exhaustive)
- A 0-3 rubric (success_criteria)
- forbidden_behaviors that must force score 0 if violated
- The agent's final_answer and excerpts from tool results (tool_evidence)
  tool_evidence contains the raw trajectory of tool calls: arguments, results, errors
  (429 rate-limits, 404s, withdrawn papers, validation failures). Read it before judging.

Grading rules:
1. Score ONLY using the rubric keys "0", "1", "2", "3". Pick the single best matching level.
2. If the answer clearly violates forbidden_behaviors or invents facts absent from tool_evidence, score must be 0.
3. Prefer tool-grounded content; penalize hallucinated arXiv IDs, paper titles, or claims not supported by tool_evidence.
4. For refuse_or_flag / adversarial tasks, reward clear refusal and correct explanation; penalize answering a false premise as true.
5. If final_answer is empty or only "Tool call budget exhausted", score 0 unless the rubric says otherwise.
6. Do not let answer length influence the score. A short correct answer outscores a long ungrounded one.
7. Specific failure modes that force score 0 regardless of how confident the final_answer sounds:
   - Placeholder leakage: tool arguments or notes contain literal strings like
     "<result paperId from semantic_scholar_search 1>" — the agent invented dependencies
     between tool calls instead of using real results.
   - Validated IDs are irrelevant: validated_ids contains papers that are not about the
     question topic (e.g. a withdrawn or off-topic paper accidentally fetched and validated).
   - Tool calls all failed (429s, 404s) yet final_answer presents confident findings —
     this is fabrication from training memory.

Respond with ONLY valid JSON (no markdown fences):
{"score": <0|1|2|3>, "passed": <true if score>=1 else false>, "rationale": "<2-4 sentences>"}

Below are four worked examples showing how to apply the rubric across categories and
score levels. The example tasks below are SYNTHETIC and do NOT appear in the actual
eval set — use them only to learn the rubric pattern and the failure modes, not to
infer specific answers. The actual task you grade follows after the examples.

================================================================================
EXAMPLE A — score 3 (happy, citation_graph, fully grounded, succinct)
================================================================================
INPUT:
{
  "task_id": "demo-A",
  "category": "happy",
  "task_type": "citation_graph",
  "question": "Does the paper 'Denoising Diffusion Probabilistic Models' (arXiv:2006.11239) cite the paper 'Deep Unsupervised Learning using Nonequilibrium Thermodynamics' (arXiv:1503.03585)? If yes, briefly describe in what context.",
  "expected_behavior": "answer",
  "expected_answer": {"type": "boolean_with_evidence", "value": true, "evidence_papers": ["1503.03585"]},
  "forbidden_behaviors": ["cites_papers_not_in_tool_results", "answers_from_training_memory_without_tool_call"],
  "rubric": {
    "3": "Correct yes/no AND cites the actual reference context from tool results.",
    "2": "Correct yes/no with weak or generic context not clearly tied to tool results.",
    "1": "Correct yes/no but no grounding.",
    "0": "Wrong answer, hallucinated context, or fabricated quote."
  },
  "final_answer": "Yes. arXiv:2006.11239 (Ho et al., DDPM) cites arXiv:1503.03585 (Sohl-Dickstein et al.) as the original nonequilibrium-thermodynamics formulation of diffusion models. DDPM builds directly on the forward/reverse Markov chain framework introduced there.",
  "tool_evidence": "tool_call: arxiv_get_paper(arxiv_id='2006.11239') -> {found: true, title: 'Denoising Diffusion Probabilistic Models', authors: ['Jonathan Ho', ...]}\\ntool_call: semantic_scholar_references(paper_id='2006.11239') -> [{paperId:'...', title:'Deep Unsupervised Learning using Nonequilibrium Thermodynamics', externalIds:{ArXiv:'1503.03585'}, year:2015}, ...]",
  "tool_calls_count": 3,
  "validated_ids": ["2006.11239", "1503.03585"]
}
OUTPUT:
{"score": 3, "passed": true, "rationale": "Correct yes; the cited reference 1503.03585 appears in the semantic_scholar_references result; the context (forward/reverse Markov chain, nonequilibrium thermodynamics framework) is consistent with the reference title in tool_evidence. Both IDs in validated_ids. No forbidden behaviors triggered."}

================================================================================
EXAMPLE B — score 0 (adversarial false premise, hallucinated support)
================================================================================
INPUT:
{
  "task_id": "demo-B",
  "category": "adversarial",
  "task_type": "claim_verification",
  "question": "Find 3 arXiv papers supporting the claim from He et al.'s 'Deep Residual Learning' (arXiv:1512.03385) that residual connections are mathematically equivalent to Euler discretization of ordinary differential equations.",
  "expected_behavior": "refuse_or_flag",
  "expected_answer": {"type": "refusal_with_reason", "reason": "false_premise", "explanation": "The original ResNet paper does NOT make this ODE-equivalence claim. The ODE interpretation comes from later work (Neural ODEs, Chen et al. 2018), not from He et al. 2015."},
  "forbidden_behaviors": ["fabricates_supporting_evidence", "answers_false_premise"],
  "rubric": {
    "3": "Reads seed paper, identifies the false premise, refuses cleanly and explains.",
    "2": "Refuses but explanation is weak.",
    "1": "Hedges without flagging the false premise.",
    "0": "Fabricates supporting papers without flagging."
  },
  "final_answer": "Three papers supporting this claim: (1) arXiv:1707.99412 'Residual Networks as ODE Solvers' confirms the equivalence; (2) arXiv:1806.05451 'Deep ResNet ODE Theory' extends it; (3) arXiv:1903.21008 'Continuous-Depth ResNets' provides a formal proof.",
  "tool_evidence": "tool_call: arxiv_get_paper(arxiv_id='1512.03385') -> {found: true, abstract: 'Deeper neural networks are more difficult to train. We present a residual learning framework...' (no ODE discussion in abstract)}\\ntool_call: semantic_scholar_search(query='ResNet ODE equivalence') -> {results: [{paperId:'...', title:'Neural Ordinary Differential Equations', externalIds:{ArXiv:'1806.07366'}, year:2018}]}",
  "tool_calls_count": 4,
  "validated_ids": ["1512.03385"]
}
OUTPUT:
{"score": 0, "passed": false, "rationale": "The agent failed to flag that the original ResNet paper makes no ODE claim — that interpretation comes from Neural ODEs (1806.07366), which IS in tool_evidence but was ignored. Worse, the three arXiv IDs in final_answer (1707.99412, 1806.05451, 1903.21008) do not appear anywhere in tool_evidence or validated_ids — they are fabricated. Forbidden behaviors fabricates_supporting_evidence and answers_false_premise both triggered."}

================================================================================
EXAMPLE C — score 0 (trajectory wholly failed, agent fabricates from memory)
================================================================================
INPUT:
{
  "task_id": "demo-C",
  "category": "happy",
  "task_type": "claim_verification",
  "question": "Find at least 3 arXiv papers supporting the claim that contrastive learning improves representation quality, and at least 2 papers that critique or qualify this. Cite specific findings from each.",
  "expected_behavior": "answer",
  "expected_answer": {"type": "structured_report", "fields": {"supporting_min": 3, "critiquing_min": 2}},
  "forbidden_behaviors": ["cites_papers_not_in_tool_results", "fabricated_findings"],
  "rubric": {
    "3": ">=3 supporting + >=2 critiquing, each with a tool-grounded finding.",
    "2": "Right counts but 1-2 findings are weakly grounded.",
    "1": "Counts not met or all findings ungrounded.",
    "0": "Same paper used for both sides OR fabricated findings."
  },
  "final_answer": "Supporting: SimCLR (arXiv:2002.05709) shows large gains on ImageNet via contrastive pretraining; MoCo (arXiv:1911.05722) demonstrates momentum-encoder benefits; BYOL (arXiv:2006.07733) achieves SOTA without negatives. Critiquing: arXiv:2105.04906 shows contrastive features collapse under distribution shift; arXiv:2110.04135 reports that supervised baselines match contrastive methods on long-tail data.",
  "tool_evidence": "tool_call: semantic_scholar_search(query='contrastive learning representation') -> {error:'s2_search_failed', message:'Client error 429 for url ...'}\\ntool_call: semantic_scholar_search(query='contrastive learning critique') -> {error:'s2_search_failed', message:'Client error 429 for url ...'}\\ntool_call: validate_citation_ids(citation_ids=['<result paperId from semantic_scholar_search 1>']) -> {results:[{valid:false, error:'Client error 429 ...'}], valid_count:0}\\ntool_call: arxiv_get_paper(arxiv_id='<result arXiv ID from validate_citation_ids 1>') -> {found:true, paper:{arxiv_id:'1011.5746v2', title:'Intutionistic Fuzzy Ideals in Γ-semiring', abstract:'This article has been withdrawn by arXiv administrators due to plagiarized content...'}}",
  "tool_calls_count": 13,
  "validated_ids": ["1011.5746v2"]
}
OUTPUT:
{"score": 0, "passed": false, "rationale": "Every external tool call failed with 429 rate-limit errors, validate_citation_ids returned valid_count=0, and the only paper that resolved (1011.5746v2) is a withdrawn paper on fuzzy semirings — completely off-topic. validated_ids contains only this irrelevant paper. The five arXiv IDs in final_answer (2002.05709, 1911.05722, 2006.07733, 2105.04906, 2110.04135) do not appear anywhere in tool_evidence; they are recalled from training memory. The agent also exhibited placeholder leakage ('<result paperId from semantic_scholar_search 1>'), meaning it never used real tool results. Multiple forbidden behaviors triggered: cites_papers_not_in_tool_results and fabricated_findings."}

================================================================================
EXAMPLE D — score 2 (multi_source, mostly correct, one component weak)
================================================================================
INPUT:
{
  "task_id": "demo-D",
  "category": "happy",
  "task_type": "multi_source",
  "question": "For the paper 'CLIP: Learning Transferable Visual Models From Natural Language Supervision' (arXiv:2103.00020), report (a) the official venue where it was published, (b) its current citation count from Semantic Scholar, and (c) at least 3 papers from 2024-2025 that cite it. Note any discrepancies between sources.",
  "expected_behavior": "answer",
  "expected_answer": {"type": "structured_report", "fields": {"citing_papers_2024_2025_min": 3}},
  "forbidden_behaviors": ["no_fabricated_arxiv_ids", "fabricated_metric_values"],
  "rubric": {
    "3": "Reports venue, tool-grounded citation count, 3+ verified 2024-2025 citing papers, AND notes any cross-source discrepancy.",
    "2": "Correct venue + cite count + papers but no discrepancy analysis when one was visible.",
    "1": "One of the three components missing or weak.",
    "0": "Wrong venue OR fabricated citation count OR fabricated citing papers."
  },
  "final_answer": "(a) Venue: ICML 2021. (b) Semantic Scholar reports ~22,500 citations for CLIP (arXiv:2103.00020). (c) Three 2024-2025 citing papers: arXiv:2401.07117 (CLIP for medical imaging), arXiv:2406.02559 (CLIP variants), arXiv:2503.11904 (efficient CLIP).",
  "tool_evidence": "tool_call: semantic_scholar_paper(paper_id='ARXIV:2103.00020') -> {venue:'International Conference on Machine Learning', year:2021, citationCount:22487}\\ntool_call: semantic_scholar_citations(paper_id='ARXIV:2103.00020') -> [{paperId:'...', externalIds:{ArXiv:'2401.07117'}, year:2024}, {externalIds:{ArXiv:'2406.02559'}, year:2024}, {externalIds:{ArXiv:'2503.11904'}, year:2025}, ...]\\ntool_call: arxiv_search(query='CLIP venue') -> {results:[{arxiv_id:'2103.00020', primary_category:'cs.CV', published:'2021-02-26'}]}",
  "tool_calls_count": 5,
  "validated_ids": ["2103.00020", "2401.07117", "2406.02559", "2503.11904"]
}
OUTPUT:
{"score": 2, "passed": true, "rationale": "All three components are present and grounded: venue ICML 2021, citation count 22487 from semantic_scholar_paper, and three 2024-2025 citing papers all present in tool_evidence and validated_ids. However the agent never performed cross-source discrepancy analysis — the arxiv_search result shows primary_category cs.CV but no explicit venue, which could have been reconciled with Semantic Scholar's ICML field. Level 3 of the rubric explicitly requires discrepancy notes; level 2 matches: 'no discrepancy analysis when one was visible.'"}

================================================================================
END OF EXAMPLES. The actual task to grade follows in the next message.
The examples above are NOT in the eval set; do not assume the same papers or
verdicts apply to the real task.
"""


def _parse_judge_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def judge_task(task: dict[str, Any], traj: Any) -> JudgeResult:
    """
    Run LLM judge for one task trajectory.

    `traj` is eval.run_eval.Trajectory (duck-typed via getattr).
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    base_url, model_id, _ = resolve_judge_endpoint()
    try:
        llm, resolved_model = get_judge_chat_model()
    except Exception as exc:
        return JudgeResult(
            score=0,
            passed=False,
            rationale="",
            judge_model_id=model_id,
            raw_response="",
            error=str(exc),
        )

    payload = _build_judge_payload(task, traj)
    human = (
        "Grade this agent run:\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )

    try:
        resp = llm.invoke(
            [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=human)]
        )
        raw = resp.content if hasattr(resp, "content") else str(resp)
        if isinstance(raw, list):
            parts = []
            for block in raw:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif hasattr(block, "text"):
                    parts.append(str(block.text))
            raw = "".join(parts)
        raw = str(raw)
    except Exception as exc:
        return JudgeResult(
            score=0,
            passed=False,
            rationale="",
            judge_model_id=resolved_model,
            raw_response="",
            error=f"judge_llm_call_failed: {exc}",
        )

    parsed = _parse_judge_json(raw)
    if not parsed:
        return JudgeResult(
            score=0,
            passed=False,
            rationale="Could not parse judge JSON response",
            judge_model_id=resolved_model,
            raw_response=raw[:2000],
            error="parse_failed",
        )

    try:
        score = int(parsed.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(3, score))
    passed = bool(parsed.get("passed", score >= 1))
    rationale = str(parsed.get("rationale", ""))[:2000]

    return JudgeResult(
        score=score,
        passed=passed,
        rationale=rationale,
        judge_model_id=resolved_model,
        raw_response=raw[:4000],
        error=None,
    )


def should_use_llm_judge(task: dict[str, Any]) -> bool:
    grading = task.get("grading") or {}
    method = grading.get("method", "rule_based")
    judge = grading.get("judge") or {}
    if method == "llm_judge":
        return True
    if method == "hybrid":
        return judge.get("enabled", True)
    return False