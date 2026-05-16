"""
narrate.py  —  Part 2: AI-Assisted Narration  (using Groq)
-----------------------------------------------------------
Reads metrics_summary.txt (produced by Part 1) and calls the Groq API
to generate three outputs:

  1. Bottleneck analysis   — what the data says and what it implies
  2. Questions to ask      — for a transformation leader to ask the team
  3. CIO summary paragraph — 3-5 sentences, ready to use as a first draft

Usage:
    export GROQ_API_KEY=your_key_here
    python narrate.py --input metrics_summary.txt

    # Try different prompt strategies:
    python narrate.py --input metrics_summary.txt --variant sceptic
    python narrate.py --input metrics_summary.txt --variant questions-first

Output is printed to console and saved to narration_{variant}.txt
An observation log is appended after every run — this is your
raw evidence for the book.

Getting a Groq API key:
    Go to https://console.groq.com, sign up, and create an API key.
    Set it: export GROQ_API_KEY=gsk_xxxxxxxxxxxx
"""

import argparse
import datetime
import json
import os
import ssl
import sys
import urllib.request
import urllib.error
from pathlib import Path


# ── SSL fix (macOS certificate issue) ────────────────────────────────────────
# Safe for personal API calls — don't carry this into production code.
SSL_CONTEXT = ssl.create_default_context()
SSL_CONTEXT.check_hostname = False
SSL_CONTEXT.verify_mode = ssl.CERT_NONE


# ── Groq API config ───────────────────────────────────────────────────────────

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL    = "llama-3.3-70b-versatile"   # strong reasoning, free tier


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an Agile delivery coach and enterprise transformation advisor.
You help senior leaders — heads of transformation, enterprise architects, CIOs —
interpret delivery data and act on it.

Your job is to narrate what the data actually shows, not what is generically
true about software teams. Be specific. Name the stage, name the number,
name the implication.

Rules:
- Never invent data you were not given.
- If the data is ambiguous, say so rather than filling the gap with assumptions.
- Distinguish between what the data proves and what it suggests.
- do not suggest process improvements unless you can name the specific stage, the specific number, and the specific action.
- Avoid generic Agile advice. Connect every observation to the specific numbers.
- Write for a senior audience — no jargon explanations, no padding."""


# ── Prompt variants ───────────────────────────────────────────────────────────

PROMPTS = {

"standard": """Here is a delivery metrics summary for a software team.
Each row represents how long issues spent in each stage of their workflow.
The data covers real issues tracked in Jira.

{metrics}

Based on this data, provide three things:

1. BOTTLENECK ANALYSIS (200-300 words)
   - Where is the primary constraint in this delivery system?
   - What does the gap between median and mean tell us about how work
     gets stuck — is this consistent slowness or a tail problem?
   - What are the likely organisational or structural causes
     (not technical ones) of this pattern in a large enterprise?
   - What does the high-variance pattern across multiple stages suggest
     about how this team's work is governed or prioritised?

2. QUESTIONS TO ASK THE TEAM (exactly 4 questions)
   - These should be questions a transformation leader would ask
     in a delivery review or value stream mapping session.
   - Each question must be specific to this data, not generic.
   - Format: numbered list, one sentence each.

3. CIO SUMMARY (3-5 sentences, prose only)
   - Written for a CIO or Head of Transformation reading this in 30 seconds.
   - Name the constraint, its scale, its likely cause, and one
     recommended focus area.
   - No bullet points. Flowing prose. Direct, confident, no hedging.""",


"sceptic": """Here is a delivery metrics summary for a software team.

{metrics}

Step 1 — Initial analysis:
Identify the primary bottleneck and explain what the data suggests about
why work is slow. Be specific about the numbers.

Step 2 — Challenge your own analysis:
Now critique what you just said. What could be wrong or misleading about
that interpretation? What alternative explanations exist for the same data?
What would you need to know to be more confident?

Step 3 — Refined conclusion:
Given both the analysis and the critique, what is the most defensible
conclusion a transformation leader should act on?

Step 4 — CIO SUMMARY (3-5 sentences, prose only)
Written for a CIO. Name the constraint, its scale, the uncertainty,
and one recommended next step that is low-risk given that uncertainty.""",


"questions-first": """Here is a delivery metrics summary for a software team.

{metrics}

Before drawing conclusions, generate 5 questions that a skilled
value stream practitioner would want answered before interpreting this data.
These are questions about context, not the numbers — what you'd ask
a team lead to understand what's behind the metrics.

Then, assuming reasonable answers to those questions for a typical
large enterprise bank, provide:

1. BOTTLENECK ANALYSIS (150-200 words)
2. THREE QUESTIONS TO ASK IN A DELIVERY REVIEW (specific to this data)
3. CIO SUMMARY (3-5 sentences, prose only)"""

}


# ── API call ──────────────────────────────────────────────────────────────────

def call_groq(metrics_text: str, variant: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("\nError: GROQ_API_KEY environment variable not set.")
        print("Get a free key at https://console.groq.com")
        print("Then run:  export GROQ_API_KEY=gsk_xxxxxxxxxxxx")
        sys.exit(1)

    prompt_template = PROMPTS.get(variant, PROMPTS["standard"])
    user_message = prompt_template.format(metrics=metrics_text)

    payload = {
        "model": MODEL,
        "max_tokens": 1500,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_message},
        ]
    }

    print(f"Calling Groq API  (model: {MODEL}, variant: {variant}) ...")

    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type":  "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent":    "python-requests/2.31.0",
        }
    )

    try:
        with urllib.request.urlopen(req, context=SSL_CONTEXT) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]

    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"\nAPI error {e.code}: {e.reason}")
        print(f"Details: {body}")
        sys.exit(1)

    except urllib.error.URLError as e:
        print(f"\nNetwork error: {e.reason}")
        sys.exit(1)


# ── Observation log ───────────────────────────────────────────────────────────

def append_to_log(log_path: Path, variant: str, output: str,
                  notes: str = "") -> None:
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = f"""
{'='*70}
RUN: {timestamp}   VARIANT: {variant}   MODEL: {MODEL}
{'='*70}
NOTES: {notes if notes else '(none)'}

OUTPUT:
{output}

OBSERVATION (fill in manually after reviewing):
  - Did it name the right bottleneck?         Y / N / Partially
  - Were the questions useful or generic?      1=generic  2=ok  3=useful
  - Would you send the CIO paragraph?         Y / Needs editing / No
  - Any hallucinations or wrong framing?
  - What would you change in the prompt?
{'='*70}
"""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry)
    print(f"Appended to observation log: {log_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(input_path: str, variant: str, notes: str):
    out_dir = Path(input_path).parent

    print(f"\nReading  : {input_path}")
    metrics_text = Path(input_path).read_text(encoding="utf-8")
    print(f"Summary  : {len(metrics_text)} characters")
    print(f"Variant  : {variant}\n")

    output = call_groq(metrics_text, variant)

    # Console
    print("\n" + "="*70)
    print("  NARRATION OUTPUT")
    print("="*70)
    print(output)
    print("="*70 + "\n")

    # Save narration
    output_path = out_dir / f"narration_{variant}.txt"
    timestamp   = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    output_path.write_text(
        f"Generated : {timestamp}\nVariant   : {variant}\nModel     : {MODEL}\n\n{output}",
        encoding="utf-8"
    )
    print(f"Saved to : {output_path}")

    # Observation log
    log_path = out_dir / "observation_log.txt"
    append_to_log(log_path, variant, output, notes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Part 2: AI narration of delivery metrics via Groq."
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to metrics_summary.txt (output of metrics.py)"
    )
    parser.add_argument(
        "--variant", default="standard",
        choices=["standard", "sceptic", "questions-first"],
        help="Prompt variant (default: standard)"
    )
    parser.add_argument(
        "--notes", default="",
        help="Notes to record in the observation log for this run"
    )
    args = parser.parse_args()

    if not Path(args.input).exists():
        print(f"Error: file not found: {args.input}")
        sys.exit(1)

    main(args.input, args.variant, args.notes)
