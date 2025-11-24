import json
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from chains.llm_setup import get_llm
from chains.interview_chain import build_history


FEEDBACK_SYSTEM = """
You are an expert interview coach.

You will receive:
- Candidate role and experience level
- Full interview transcript (questions and answers)

You must evaluate the candidate on:
- communication (1-5): clarity, conciseness, use of appropriate language
- structure (1-5): logical flow, use of frameworks (e.g. STAR: Situation, Task, Action, Result)
- technical_depth (1-5): correctness and depth of concepts, tools, methods (adapted to role)
- confidence (1-5): assertiveness, avoidance of excessive hedging ("maybe", "I think", "I'm not sure")

Scoring rubric guideline:
- 1–2: weak / needs major improvement
- 3: average / acceptable
- 4: strong
- 5: excellent

You MUST respond strictly as a JSON object like:
{{
  "overall_feedback": "string, multi-paragraph feedback with concrete suggestions",
  "scores": {{
    "communication": int (1-5),
    "structure": int (1-5),
    "technical_depth": int (1-5),
    "confidence": int (1-5)
  }}
}}

Do NOT include any extra keys or text outside the JSON object.
"""

FEEDBACK_HUMAN = """
Candidate profile:
- Role: {role}
- Experience level: {experience_level}

Full interview transcript:
{history_text}

Now evaluate this candidate according to the scoring rubric and return JSON only.
"""


def run_feedback_chain(
    role: str,
    experience_level: str,
    answers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Call the LLM to generate final feedback and scores.

    Returns:
    - dict with keys: overall_feedback (str), scores (dict[str, int])
    """
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", FEEDBACK_SYSTEM),
            ("human", FEEDBACK_HUMAN),
        ]
    )

    history_text = build_history(answers)
    messages = prompt.format_messages(
        role=role,
        experience_level=experience_level,
        history_text=history_text,
    )

    response = llm.invoke(messages)
    content = response.content

    print("\n[LLM RAW FEEDBACK OUTPUT]")
    print(content)

    # Robust parsing + defaults
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        print("[WARN] Could not parse feedback JSON. Using fallback.")
        data = {
            "overall_feedback": (
                "I had trouble generating detailed feedback, but overall you seem to "
                "communicate clearly. Focus on structuring your answers and adding more "
                "specific examples with impact."
            ),
            "scores": {
                "communication": 3,
                "structure": 3,
                "technical_depth": 3,
                "confidence": 3,
            },
        }

    # Ensure required keys exist
    if "overall_feedback" not in data or not isinstance(data["overall_feedback"], str):
        data["overall_feedback"] = (
            "Overall good attempt. Focus on clearer structure and adding more details "
            "about your actions and impact."
        )

    default_scores = {
        "communication": 3,
        "structure": 3,
        "technical_depth": 3,
        "confidence": 3,
    }

    scores = data.get("scores") or {}
    normalized_scores = {}
    for key, default_val in default_scores.items():
        val = scores.get(key, default_val)
        # Clamp scores to 1–5 and ensure int
        try:
            val = int(val)
        except (TypeError, ValueError):
            val = default_val
        val = max(1, min(5, val))
        normalized_scores[key] = val

    data["scores"] = normalized_scores
    return data
