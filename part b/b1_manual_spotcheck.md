# B1 source spot-check record

Fifteen rows were selected reproducibly with seed `2026` (Python `random.sample`, 1-based row numbers from the combined dataset) and checked against the named cleaned corpus files. The review confirmed the cited source contains the key fact or section used in each response; it does not replace the student’s final review for interpretation, completeness, or course-specific expectations.

| Row | Source | Claim checked |
|---:|---|---|
| 7 | RBI Commercial Banks Credit Facilities Directions | Bank–LSP conditions, customer protection, technology/data, reporting, and loss-sharing topics |
| 8 | RBI Commercial Banks Credit Facilities Directions | Digital-lending chapter versus gold/silver collateral chapter coverage |
| 15 | RBI Internal Ombudsman Directions | Banks, NBFCs, non-bank system participants, and credit information companies |
| 21 | RBI Credit Information Reporting Directions | CIC membership, reporting/dissemination, and data formats |
| 27 | Basel III NSFR and LCR sources | LCR 30-day horizon versus NSFR one-year funding horizon |
| 29 | Basel III Leverage Ratio Framework | Excessive leverage concern and non-risk-based backstop purpose |
| 32 | Basel III NSFR | Asset liquidity, residual maturities, and off-balance-sheet exposures |
| 33 | Basel III LCR | Quantitative LCR standard and complementary monitoring tools |
| 36 | IRDAI Regulatory Sandbox Regulations, 2025 | Cited Insurance Act / IRDAI Act powers and advisory committee consultation |
| 37 | IRDAI Cybersecurity Guidelines amendment | Regional/head-office governance condition for branch committees |
| 39 | IRDAI Registration Regulations, 2024 | Registration, capital structure, share transfers, amalgamation, and Gazette commencement |
| 40 | IRDAI Registration Regulations, 2024 | Scope topics named in the regulations |
| 41 | FATF Recommendations | AML, terrorist financing, proliferation financing, and international standards role |
| 42 | FATF Recommendations | National implementation of international standards |
| 48 | SEBI Institutional Trading Platform Regulations, 2013 | Specified-securities scope of the named platform regulation |

The checker also validates JSONL parsing, exact field names, unique instructions, train/eval counts, source-file presence, response length, sentence count, question-type coverage, prompt-pattern frequency, and PDF page count.
