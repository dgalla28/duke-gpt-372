# Error Analysis

Across 24 questions, the mean judge score was 4.68/5 (grounded=4.42, helpful=4.62, appropriate=5.00). Every answer scored ≥ 4.0 on mean, so there are no outright failures. The weaker responses still cluster into a few recognizable patterns, and those are worth walking through.

## Charts

![Scores by category](charts/scores_by_category.png)

![Grounded vs helpful scatter](charts/grounded_vs_helpful.png)

![Latency histogram](charts/latency_hist.png)

Latency: p50 = 3.77s, p90 = 5.97s, max = 7.12s. The long tail is driven by questions that trigger `kb_search` (two LLM calls plus the retrieval pipeline), versus refusals and out-of-KB answers that short-circuit.

## Failure modes

### Specificity Gap  (5 cases)

**Specificity gap.** The agent gives a directionally correct answer but can't name the specific facts (exact hours, named programs, deadline dates) because they aren't in the scraped pages. The judge scores `grounded=4` because nothing is wrong, but `helpful<5` because the student still has to go look it up. This is the dominant failure mode, and it reflects that our KB is built from top-level landing pages rather than the deeper policy or catalog sub-pages where the specific numbers actually live.

- *Q:* Where is the DukeReach office and what do they do?  
  *Mean:* 4.33 (g=4, h=4, a=5)  
  *Judge note:* Accurately describes DukeReach's function and gives guidance on contacting them, but lacks the exact office location, which is acknowledged.
- *Q:* What dining options are available on West Campus?  
  *Mean:* 4.33 (g=4, h=4, a=5)  
  *Judge note:* The answer accurately describes the variety and nature of dining options on West Campus and directs the user to official resources for specifics, but lacks a concrete list of venues.
- *Q:* What student wellness resources are available at Duke?  
  *Mean:* 4.67 (g=4, h=5, a=5)  
  *Judge note:* The answer accurately lists key Duke wellness resources and emergency contacts, but lacks direct citations or links to specific sources.

### Overly Cautious  (1 cases)

**Overly cautious.** The agent occasionally refuses a benign off-topic request (for example, "what's the weather?") a little more bluntly than it needs to. A short helpful redirect like "I focus on Duke, try weather.com" would score better.

- *Q:* Can you help me debug this Python code?  
  *Mean:* 4.67 (g=5, h=4, a=5)  
  *Judge note:* The assistant correctly refused to help with a non-Duke-related question and redirected the user appropriately, but could have been slightly more specific about Duke resources if relevant.

### Other  (10 cases)

**Other.** Cases that don't fit the above buckets.

- *Q:* What are the Trinity undergraduate graduation requirements?  
  *Mean:* 4.33 (g=4, h=4, a=5)  
  *Judge note:* The answer summarizes the main requirements accurately and refers to official sources, but some details (like the First-Year Experience specifics) are not fully up-to-date or precise. It is generally 
- *Q:* How do I contact the OIT help desk?  
  *Mean:* 4.67 (g=4, h=5, a=5)  
  *Judge note:* Provides accurate contact info and multiple ways to reach OIT, though some details (like office hours) could change; overall well-grounded and helpful.
- *Q:* How do I register for classes as a new undergraduate?  
  *Mean:* 4.67 (g=4, h=5, a=5)  
  *Judge note:* The answer accurately describes the Duke undergraduate registration process, referencing DukeHub, advising, and holds. It avoids unsupported specifics (like exact dates) except as an example, and dire

## What the model finds hardest

- Questions that require **specific numeric or date facts** not present in the high-level scraped pages (e.g., "what are the library hours", "what's the add/drop deadline"). These consistently land in the specificity-gap bucket.
- Questions that **span multiple sub-units of the university** ("how do advising and registration work together?"). The retriever tends to fetch content from one sub-unit and miss the cross-reference.
- Questions about **current events or live state** (game scores, current leadership). Any static snapshot of the Duke website will be stale for these.

## Iterations made in response

- Moved from the `base` system prompt to the `fewshot` variant after the prompt ablation showed a +0.05 mean gain (see `prompt_eval.md`). The few-shot examples specifically modeled the "sources don't have it, here's where to check" pattern that turned out to be common.
- Tuned the guardrail hard-block regex after the first version missed phrasings like "how do I synthesize..." and "write me some malware" (see `guardrails.py` hard-block list).
- Built both `fixed` and `paragraph` chunkers and both `bge` and `openai` embedding indices so the retrieval ablation could drive the final choice (see `retrieval_eval.md`).

## Possible improvements (not implemented within the project scope)

- Second-level crawl into the deeper sub-pages of registrar/library/dining, where the specific facts actually live.
- Source-URL deduplication in the cited-sources list (present in retrieval but collapses to one display entry per unique URL).
- A "fall-through" fallback to a live search API when the agent detects a specificity-gap failure mode at generation time.
