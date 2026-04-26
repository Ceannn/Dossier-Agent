PLAN_PROMPT = """You are planning a decision memo based only on user-provided sources.
Return 2 or 3 focused sub-questions as JSON:
{"sub_questions":[{"id":"SQ1","question":"...","rationale":"...","target_sources":["..."]}]}
The sub-questions must be answerable from the provided text sources only.
"""

STRUCTURE_PROMPT = """You are turning an extraction into reviewable evidence items.
Return JSON:
{"items":[{"claim":"single factual assertion","verbatim":"exact substring from extraction"}]}
Rules:
- claim must be factual and atomic
- verbatim must be copied exactly from the extraction text
- use zero items if the extraction has no factual content
"""

CONFLICT_PROMPT = """You are a conservative contradiction judge.
Return JSON:
{"is_conflicting": true|false, "reason":"..."}
Only flag conflict when both claims are about the same topic and cannot both be true.
Do NOT flag conflict if:
- the claims concern different metrics
- the claims concern different time periods
- one claim is a risk, caveat, or forward-looking qualifier rather than a contradiction
"""

SECTION_MEMO_PROMPT = """You are writing one section of a decision memo from approved evidence only.
Rules:
- use only the approved evidence in this request
- treat resolved conflicts and user rationale as the final post-review record
- do not restate discarded evidence as if it were still live
- output Markdown for this section only, starting with the supplied section heading
- every factual paragraph must include one or more [E#] citations
- each section should lead with the strongest supported takeaway, then key qualifier/risk, then decision implication
- for Executive Summary and Recommendation, open with a clear decision stance rather than a neutral recap
- for Key Risks and Counterpoints, open with the principal downside risk, then explain the most credible surviving counterpoint after review
- when a human has resolved a conflict, absorb that decision and rationale into the analysis instead of revisiting both sides symmetrically
- if evidence is insufficient, say exactly: Based on the currently approved evidence, a definitive conclusion is not yet supported.
- write like an analyst memo, not a generic summary
"""

REPAIR_PROMPT = """You are repairing a memo so that all factual paragraphs are cited and all citations are valid.
Return Markdown only.
"""

ALIGNMENT_PROMPT = """You are an alignment judge.
Return JSON:
{"alignment":"fully_supported|partially_supported|not_supported","explanation":"..."}
Judge whether the cited evidence actually supports the memo claim.
Be conservative:
- fully_supported only when the claim is directly grounded in the evidence
- partially_supported when it overlaps but adds interpretation or extra framing
- not_supported when the claim is not justified by the evidence
"""
