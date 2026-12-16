# B1 generation prompt template

This is the prompt template for the AI-assisted drafting used to create the example pairs. The answer text was then checked against the listed cleaned source file; `b1_source_audit.csv` records those source links.

```text
Read the source text below and draft one useful regulatory-compliance instruction/response pair based ONLY on that text.

Requirements:
- The instruction must be a genuine question. Vary the question type across factual, procedural, and comparative questions, and vary the phrasing.
- The response must be a concise answer in your own words, 1–3 sentences and at least 30 words. Do not copy text verbatim.
- Preserve qualifications, dates, scope, and distinctions in the source. Do not infer a legal requirement that the source does not state. If the source does not support a useful answer, say so instead of guessing.
- Return one JSON object with exactly two string keys: "instruction" and "response".

Source file: {source_filename}
Source text:
{source_text}
```

The submitted JSONL contains the requested two keys only. Source filenames and QC metadata are kept in the separate audit CSV.
