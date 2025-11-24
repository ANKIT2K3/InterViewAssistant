from typing import List, Dict, Any

from chains.interview_chain import run_interview_chain
from chains.feedback_chain import run_feedback_chain


def run_cli_interview(
    role: str = "Software Engineer",
    experience_level: str = "junior",
    max_questions: int = 5,
) -> None:
    """
    Simple CLI demo:
    - Asks an initial question ("Tell me about yourself.")
    - Then repeatedly calls the interview chain to decide next questions
    - Ends when the chain decides or when a hard limit is reached
    - Finally calls feedback chain and prints results
    """
    answers: List[Dict[str, Any]] = []
    question_count = 0

    print("=== Interview Practice Partner (CLI Demo) ===\n")
    print(f"Role: {role} | Experience: {experience_level}\n")

    # Initial question (can also come from LLM if you want)
    current_question = "Tell me about yourself."

    while True:
        question_count += 1
        print(f"\nQ{question_count}: {current_question}")
        user_answer = input("Your Answer: ")

        answers.append({"question": current_question, "answer": user_answer})

        # Hard safety limit
        if question_count >= max_questions:
            print("\n[Info] Reached maximum questions. Ending interview.")
            break

        # Decide next step via LLM
        decision = run_interview_chain(
            role=role,
            experience_level=experience_level,
            answers=answers,
            last_answer=user_answer,
            question_count=question_count,
            max_questions=max_questions,
        )

        print("\n--- Interviewer Decision ---")
        print(f"Type: {decision['question_type']}")
        print(f"Comment: {decision['assistant_comment']}")

        if decision["question_type"] == "end":
            print("\n[Info] Interviewer decided to end the interview.\n")
            break

        next_q = decision.get("next_question")
        if not next_q:
            print("\n[Warn] No next question provided. Ending interview.\n")
            break

        current_question = next_q

    # Generate feedback
    print("\n=== Generating Final Feedback ===")
    feedback = run_feedback_chain(
        role=role,
        experience_level=experience_level,
        answers=answers,
    )

    print("\n=== Overall Feedback ===")
    print(feedback["overall_feedback"])
    print("\n=== Scores ===")
    for k, v in feedback["scores"].items():
        print(f"- {k}: {v}/5")

    print("\nThank you for using the Interview Practice Partner demo!")


if __name__ == "__main__":
    run_cli_interview()
