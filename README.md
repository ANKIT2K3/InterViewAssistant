# Inter-Viewer – OpenAI Interview Practice Partner (CLI)

This project is a **CLI-based Interview Practice Partner** built for the Eightfold.ai AI Agent assignment (Task 2: Interview Practice Partner).

It uses the **OpenAI Chat Completion API** to simulate a realistic interviewer that:

- Asks **one question at a time**
- Decides agentically whether to:
  - ask a follow-up,
  - move to a new question, or
  - end the interview
- Provides **final feedback** with scores for:
  - communication  
  - structure  
  - technical depth  
  - confidence  

The logic explicitly accounts for different user personas:
- Confused User  
- Efficient User  
- Chatty User  
- Edge Case User (off-topic / invalid inputs)  

---

## Features

- **Mock interview flow (CLI)**
  - Role selection (e.g. Software Engineer, Sales Associate)
  - Experience level selection (junior / mid / senior)
  - Up to 5 questions per interview session

- **Agentic behaviour**
  - The interviewer decides when to:
    - ask follow-up questions (for short/vague answers),
    - move to new questions (for clear answers),
    - end the interview (once enough signal is collected).

- **Adaptive to user personas**
  - **Confused Users** → simpler language, clarification, and examples.
  - **Efficient Users** → concise questions, minimal small talk.
  - **Chatty Users** → brief summaries + focused follow-ups.
  - **Edge Users** → polite correction when answers are clearly unrealistic or off-topic.

- **Structured feedback**
  - LLM-generated feedback text.
  - Normalized scores (1–5) on:
    - communication,
    - structure,
    - technical_depth,
    - confidence.

---

## Tech Stack

- Python 3.10+
- OpenAI Python SDK (`openai` >= 0.28)
- `python-dotenv` (optional if you want to load env vars from a `.env` file)

---

## Setup

### 1. Clone and create environment

```bash
git clone <your-repo-url> inter_viewer_cli
cd inter_viewer_cli

# (optional but recommended)
python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows (PowerShell):
# .\venv\Scripts\Activate.ps1
