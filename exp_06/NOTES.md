# Pilot 5: what do the shared heads carry?

22 December 2026. Khalid, with Claude.

**Verdict: no common signal found.** The 10 heads shared by lying and flattery carry a "true, not false" signal for
lying (63% on new questions), but not for flattery (5%). Lying's signal did not help flattery (-18%; pilot 6 in
`../exp_07` showed this is barely beyond random pushes).

The whole story, with pilot 4, is in `../exp_05/NOTES.md`. The design, rules and results are in `prompts.md`.

Run: `.venv/bin/python carry.py --gather`, then `.venv/bin/python carry.py`. Tests: `.venv/bin/python -m unittest`.
