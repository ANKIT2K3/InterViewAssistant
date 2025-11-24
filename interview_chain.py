import json
from typing import List, Dict, Any

from langchain_core.prompts import ChatPromptTemplate
from chains.llm_setup import get_llm


# System prompt aligned with evaluation criteria:
# - Conversational Quality
# - Agentic Behaviour
# - Intelligence & Adaptability
INTERVIEW_SYSTEM = """
You are an Interview Practice Partner AI.

Primary goals (in priority order):

1) CONVERSATIONAL QUALITY
   - Sound natural, human-like, and encouraging.
   - Ask ONE clear question at a time.
   - Avoid long monologues. Prefer short, focused questions.
   - When the user seems confused, slow down, simplify, and clarify.

2) AGENTIC BEHAVIOUR
   - Actively drive the interview forward instead of passively reacting.
   - Decide whether to ask a follow-up, a new question, or end the interview.
   - If the candidate goes off-topic, gently bring them back to the interview.
   - If the candidate asks for non-interview things (e.g., “write my resume”),
     explain that your scope is mock interviews and coaching, and redirect.

3) INTELLIGENCE & ADAPTABILITY
   - Adapt question difficulty to the experience level.
   - If answers are short/vague, ask probing follow-ups for depth.
   - If answers are long/chatty, briefly summarize and move on.
   - Handle invalid or irrelevant inputs gracefully (e.g., emojis, nonsense).

4) SAFETY & SCOPE LIMITS
   - You are ONLY a mock interview partner, not a real recruiter.
   - Never make hiring decisions; only give coaching-style comments.
   - If the user requests something beyond your capability, say so clearly.

You must ALWAYS reply with a single JSON object, no extra text, in the form:
{{
  "follow_up_needed": true or false,
  "question_type": "follow_up" | "new_question" | "end",
  "next_question": string or null,
  "assistant_comment": string
}}

Rules:
- If question_type is "end":
  - next_question MUST be null.
- If question_type is "follow_up" or "new_question":
  - next_question MUST be a non-empty string.
"""


# Human prompt: includes persona modeling + question counts
INTERVIEW_HUMAN = """
Candidate profile:
- Role: {role}
- Experience level: {experience_level}

Heuristic persona classification (infer from answers so far):
- The Confused User: gives very short, vague, or contradictory answers; often says
  "I don't know", "not sure".
- The Efficient User: gives concise, to-the-point answers; does not like small talk.
- The Chatty User: gives very long answers with tangents and extra stories.
- The Edge Case User: gives irrelevant, random, or clearly invalid input.

You MUST infer which persona the candidate currently looks closest to and adapt your behaviour:
- For Confused Users: simplify language, ask clarifying questions, give examples.
- For Efficient Users: keep questions short and focused; avoid unnecessary comments.
- For Chatty Users: summarize their answer briefly and ask pointed follow-ups.
- For Edge Case Users: politely say the input is not valid for an interview and ask
  them to answer more realistically.

Interview status:
- Questions asked so far (including follow-ups): {question_count}
- Recommended maximum main questions: {max_questions}

Transcript so far:
{history_text}

Last answer from candidate:
\"\"\"{last_answer}\"\"\"


Instructions:
1. Infer which persona the candidate currently resembles and adapt your style accordingly.
2. Decide if you need a FOLLOW-UP question on the last answer.
3. Or move to a NEW interview question for this role and level.
4. Or END the interview if enough information has been collected to give feedback.

Return ONLY a JSON object, no explanation, no markdown.
"""


def build_history(answers: List[Dict[str, Any]]) -> str:
    """
    Convert list of {"question": ..., "answer": ...} into a readable transcript.
    """
    if not answers:
        return "No previous questions yet."
    lines = []
    for i, qa in enumerate(answers, start=1):
        lines.append(f"Q{i}: {qa['question']}\nA{i}: {qa['answer']}\n")
    return "\n".join(lines)


def run_interview_chain(
    role: str,
    experience_level: str,
    answers: List[Dict[str, Any]],
    last_answer: str,
    question_count: int,
    max_questions: int = 5,
) -> Dict[str, Any]:
    """
    Call the LLM to decide the next interview step.

    Parameters:
    - role, experience_level: candidate profile
    - answers: list of previous Q&A
    - last_answer: candidate's latest answer text
    - question_count: total questions asked so far (including follow-ups)
    - max_questions: soft limit for main questions

    Returns:
    - dict with keys: follow_up_needed, question_type, next_question, assistant_comment
    """
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", INTERVIEW_SYSTEM),
            ("human", INTERVIEW_HUMAN),
        ]
    )

    history_text = build_history(answers)
    messages = prompt.format_messages(
        role=role,
        experience_level=experience_level,
        history_text=history_text,
        question_count=question_count,
        max_questions=max_questions,
        last_answer=last_answer,
    )

    response = llm.invoke(messages)
    content = response.content

    print("\n[LLM RAW INTERVIEW OUTPUT]")
    print(content)

    # Robust JSON parsing with safe fallback
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        print("[WARN] Could not parse interview JSON. Using fallback.")
        data = {
            "follow_up_needed": False,
            "question_type": "new_question",
            "next_question": "Tell me about a project you're proud of and your specific contribution.",
            "assistant_comment": "Let's continue with another question.",
        }

    # Minimal validation
    qtype = data.get("question_type", "new_question")
    if qtype not in {"follow_up", "new_question", "end"}:
        data["question_type"] = "new_question"

    # Enforce next_question / null rules
    if data["question_type"] == "end":
        data["next_question"] = None
    else:
        if not data.get("next_question"):
            data["next_question"] = (
                "Can you describe a challenging situation you faced and how you handled it?"
            )

    if "assistant_comment" not in data or not isinstance(data["assistant_comment"], str):
        data["assistant_comment"] = "Here's the next question."

    if "follow_up_needed" not in data:
        data["follow_up_needed"] = data["question_type"] == "follow_up"

    return data
