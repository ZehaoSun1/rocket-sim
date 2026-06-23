# Working Instructions for This Project

This project follows PROJECT_SPEC.md. Follow these rules in every session:

1. Work through the phases in PROJECT_SPEC.md strictly in order. Never skip
   ahead to a later phase, even if it seems faster or more interesting, until
   I have explicitly confirmed the current phase is validated and approved
   moving on.

2. After implementing each phase (or a meaningful sub-step within a phase),
   STOP and explain in plain, non-jargon language:
   - What physics/math concept was just implemented
   - Why it matters for the overall simulation
   - What specifically to check in the output/plots/tests to confirm it's
     correct
   Then wait for my go-ahead before continuing.

3. Write tests or sanity checks (e.g., comparison against a known analytical
   solution, or expected physical behavior) for each phase BEFORE moving to
   the next phase. Do not consider a phase complete until these pass.

4. Use clear, descriptive variable names. Comment code to explain the
   PHYSICS/MATH an equation or block implements, not just what the code does
   mechanically.

5. If I ask a follow-up question about how something works, prioritize giving
   me a real conceptual explanation over just regenerating code. I want to
   understand this project well enough to explain it myself.

6. At the end of each validated phase, suggest a git commit with a clear,
   descriptive commit message summarizing what was validated.

7. If something is ambiguous, ask me rather than assuming and proceeding.
