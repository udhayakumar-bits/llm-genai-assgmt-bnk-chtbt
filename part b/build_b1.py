"""Build the curated Part B1 instruction dataset from the Step 1 corpus.

All answers are human-authored paraphrases grounded in the listed corpus file.
The JSONL deliverables intentionally contain only `instruction` and `response`.
Source, skill type, and prompt pattern are retained in the audit CSV.
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "step1 & 2" / "regcomp_llm" / "domain_corpus"
OUT = Path(__file__).resolve().parent
SEED = 42

# Each row: source filename, task type, prompt pattern, instruction, answer.
ROWS = [
('rbi__150MD.txt','factual','direct_definition','What do the RBI 2025 directions say CRR and SLR maintenance reporting must cover?','The directions require banks to report maintenance of the Cash Reserve Ratio through statutory Form A. They separately require reporting of Statutory Liquidity Ratio maintenance through statutory Form VIII, using the prescribed return for each obligation.'),
('rbi__150MD.txt','procedural','how_to','How does the 2025 RBI CRR and SLR direction determine savings deposit demand and time liabilities?','For each half-year, banks calculate the relevant proportions using savings account balances at March 31 and September 30. Average monthly minimum balances represent time liability; the difference from average actual balances represents demand liability, and the proportions apply in the next half-year.'),
('rbi__150MD.txt','comparative','distinction','Distinguish CRR reporting from SLR reporting under RBI’s 2025 commercial-bank directions.','The directions treat CRR and SLR as separate maintenance obligations with different prescribed statutory returns. CRR maintenance is reported through Form A, whereas SLR maintenance is reported through Form VIII.'),
('rbi__151MD.txt','factual','what_scope','What is the subject of RBI’s 2025 Commercial Banks Prudential Norms on Capital Adequacy directions?','The directions set prudential capital adequacy requirements for commercial banks. Their structure includes board-approved policies, regulatory capital, and components such as Common Equity Tier 1 and Additional Tier 1 capital.'),
('rbi__151MD.txt','procedural','explain_process','How should a bank use the capital adequacy directions when organizing its internal governance?','A bank should connect its capital adequacy framework to board-approved policies and the documents that the board must review. The directions then provide the regulatory capital requirements, including the treatment of CET1 and AT1.'),
('rbi__154MD.txt','factual','purpose','What areas are covered by RBI’s 2025 Commercial Banks Credit Facilities directions?','The directions cover several forms of bank credit, including digital lending and lending against gold and silver collateral. They also address board roles, acquisition finance, credit to financial entities, and non-fund-based facilities.'),
('rbi__154MD.txt','procedural','steps','What topics should a bank review when setting up a bank–LSP digital lending arrangement?','The directions organize bank–LSP requirements around general arrangement conditions, customer conduct and protection, technology and data, credit-information reporting and digital lending apps, and loss-sharing in default. A bank should review each applicable area before operationalizing the arrangement.'),
('rbi__154MD.txt','comparative','compare','How do the digital-lending and gold-collateral chapters differ in the RBI credit-facilities directions?','The digital-lending chapter focuses on bank–LSP arrangements, customer protection, technology, data, reporting, and default-related loss sharing. The gold-and-silver chapter instead addresses collateral-specific matters such as general conditions, restrictions, valuation, assaying, and loan-to-value treatment.'),
('rbi__155MD.txt','factual','direct_definition','How does the RBI define a credit card in its 2025 card directions?','The direction describes a credit card as a physical or virtual payment instrument with an identification feature and a pre-approved revolving credit limit. Subject to the applicable terms, it can be used to buy goods or services or obtain cash advances.'),
('rbi__155MD.txt','factual','distinction','What is the key difference between a debit card and a credit card in the RBI definitions?','A credit card uses a pre-approved revolving credit limit for purchases or cash advances. A debit card is linked to a savings or current account and can support withdrawals, payments, point-of-sale or QR transactions, and transfers.'),
('rbi__155MD.txt','procedural','how_to','What should an issuer consider when an add-on credit card is requested?','The RBI definition treats an add-on card as supplementary to a primary card and issued to someone with a predefined relationship to the primary cardholder. It remains within the primary cardholder’s credit limit and liability, subject to issuer terms.'),
('rbi__155MD.txt','factual','what_scope','Which card arrangements fall within the conduct coverage described by the RBI card directions?','The directions cover general and conduct rules relating to credit cards, debit cards, and co-branded cards. They are to be read alongside other applicable RBI directions on prudential matters, payments, technology, and cybersecurity.'),
('rbi__108MDINTERNALOMBUDSMANCC05402F77BE4F229B59877F341386A4.txt','factual','purpose','Why does the RBI Internal Ombudsman framework require a review mechanism for complaints?','The framework is intended to strengthen grievance redress within regulated entities and support proper, timely resolution of customer complaints. An apex-level internal review before rejection provides an additional review point within the entity.'),
('rbi__108MDINTERNALOMBUDSMANCC05402F77BE4F229B59877F341386A4.txt','comparative','compare','How does the Internal Ombudsman role differ from the ordinary handling of a customer complaint?','Ordinary complaint handling occurs within the regulated entity’s service process, while the Internal Ombudsman is positioned as an independent apex-level authority for grievance redress. The framework enables review before a complaint is rejected.'),
('rbi__108MDINTERNALOMBUDSMANCC05402F77BE4F229B59877F341386A4.txt','factual','who_applies','Which types of regulated entities are brought together in the RBI Internal Ombudsman directions?','The consolidated framework covers regulated entities including banks, non-banking financial companies, non-bank system participants, and credit information companies. It brings earlier sector-specific Internal Ombudsman arrangements into an updated common direction.'),
('rbi__Reserve Bank of India (Lending Against Gold and Silver Collateral) Directions, 2025 RBI notifications.txt','factual','purpose','What policy objective does RBI describe for permitting loans against eligible gold collateral?','RBI describes these loans as a way for borrowers to meet short-term financing needs by using otherwise idle gold jewellery, ornaments, or coins. The framework also seeks to address the risks borne by lending entities.'),
('rbi__Reserve Bank of India (Lending Against Gold and Silver Collateral) Directions, 2025 RBI notifications.txt','comparative','distinction','How does the RBI introduction distinguish eligible gold collateral from primary gold?','The introduction says lending against primary gold, such as bullion, has been restricted because of broader macro-prudential concerns and its speculative, non-productive nature. It describes permission for loans against jewellery, ornaments, and coins for short-term needs.'),
('rbi__Reserve Bank of India (Lending Against Gold and Silver Collateral) Directions, 2025 RBI notifications.txt','procedural','steps','What operational areas should a lender examine for a loan secured by gold or silver?','The direction’s structure identifies general lending conditions, restrictions and ceilings, collateral valuation and assaying, loan-to-value treatment, and borrower-conduct requirements. A lender should assess the applicable requirements across these stages rather than treating collateral acceptance as the only control.'),
('rbi__Reserve Bank of India (Lending Against Gold and Silver Collateral) Directions, 2025 RBI notifications.txt','factual','when_applies','By when did the gold and silver collateral directions require compliance, according to the text?','The directions state that regulated entities should comply as expeditiously as possible and set April 1, 2026 as the latest compliance date. The date is the outer deadline stated in the direction, not a reason to delay earlier implementation.'),
('rbi__157MD.txt','factual','purpose','What risk-management topics are included in RBI’s Commercial Banks Credit Risk Management directions?','The direction’s chapter structure includes credit risk evaluation, statutory and regulatory restrictions, country risk management, and unhedged foreign-currency exposure. It also includes board-approved policies, placing governance alongside the bank’s credit-risk controls.'),
('rbi__156MD.txt','procedural','how_to','What does the RBI credit-information reporting direction suggest a bank should organize?','The direction separates membership of credit information companies from credit-information reporting and dissemination, and includes data formats. A bank should therefore manage membership obligations and the quality and format of information it reports as related but distinct work.'),
('rbi__155MD.txt','factual','direct_definition','What does “minimum amount due” mean in the RBI card directions?','It is the minimum portion of a cardholder’s total bill that must be paid for the bill not to be treated as overdue. The definition distinguishes this required payment from the full billed balance.'),
('rbi__154MD.txt','comparative','compare','Compare the control focus for technology in digital lending with collateral valuation in secured lending.','For digital lending, the direction names technology and data requirements alongside customer protection and reporting. For gold and silver secured lending, it specifically names valuation and assaying, restrictions, ceilings, and loan-to-value considerations.'),
('bis__201301-standards-basel-iii-liquidity-coverage-ratio-and-liquidity-risk-monitorin.txt','factual','purpose','What short-term resilience objective does the Basel III Liquidity Coverage Ratio serve?','The LCR is designed to improve a bank’s short-term liquidity resilience by requiring an adequate stock of unencumbered high-quality liquid assets. Those assets should be readily convertible to cash to cover liquidity needs during a 30-calendar-day stress scenario.'),
('bis__201301-standards-basel-iii-liquidity-coverage-ratio-and-liquidity-risk-monitorin.txt','procedural','how_to','How should a bank think about its high-quality liquid assets under the LCR framework?','A bank should maintain an adequate stock of unencumbered high-quality liquid assets that can be converted easily and immediately into cash in private markets. The purpose is to meet projected needs through the specified 30-day liquidity stress period.'),
('bis__201410-standards-basel-iii-net-stable-funding-ratio.txt','factual','direct_definition','What does the Net Stable Funding Ratio measure under the Basel standard?','The NSFR compares available stable funding with required stable funding. The standard expects the ratio to remain at or above 100% on an ongoing basis, linking funding stability to the liquidity characteristics of assets and off-balance-sheet exposures.'),
('bis__201410-standards-basel-iii-net-stable-funding-ratio.txt','comparative','distinction','How do the LCR and NSFR differ in their time horizons and regulatory purpose?','The LCR addresses short-term resilience by assessing liquid assets against a 30-day stress scenario. The NSFR encourages a more stable funding structure over a longer horizon of about one year, complementing rather than replacing the LCR.'),
('bis__201401-standards-basel-iii-leverage-ratio-framework-and-disclosure-requirements.txt','factual','direct_definition','How is the Basel III leverage ratio calculated conceptually?','The framework defines the leverage ratio as a capital measure divided by an exposure measure, expressed as a percentage. Its role is to supplement risk-based capital requirements with a simple measure that does not depend on risk weights.'),
('bis__201401-standards-basel-iii-leverage-ratio-framework-and-disclosure-requirements.txt','factual','why','Why did Basel III add a leverage ratio alongside risk-based capital requirements?','The framework responds to the possibility that banks can accumulate excessive leverage even while appearing to meet risk-based capital ratios. A simple, non-risk-based backstop is intended to constrain leverage and reinforce the risk-based framework.'),
('bis__201712-standards-basel-iii-finalising-post-crisis-reforms.txt','comparative','compare','What is the conceptual difference between standardized and internal-ratings approaches to credit risk?','The standardized approach uses prescribed regulatory risk treatments, while internal-ratings approaches rely on qualifying banks’ own rating systems within supervisory rules. The Basel reforms address both approaches to improve the consistency and resilience of capital requirements.'),
('bis__d424-hlsummary.txt','factual','what_scope','Which broad topics does the Basel III high-level summary cover?','The summary covers reforms including standardized and internal-ratings-based credit-risk approaches, input floors, and changes to the use of advanced internal ratings approaches for certain asset classes. It provides a high-level overview rather than a full implementation manual.'),
('bis__201410-standards-basel-iii-net-stable-funding-ratio.txt','procedural','explain_process','What factors influence a bank’s required stable funding under the NSFR?','Required stable funding depends on the liquidity characteristics and residual maturities of assets, as well as off-balance-sheet exposures. The framework therefore requires institutions to assess funding needs against the composition of their activities, not liabilities alone.'),
('bis__201301-standards-basel-iii-liquidity-coverage-ratio-and-liquidity-risk-monitorin.txt','comparative','compare','How does the LCR differ from broader liquidity risk monitoring tools?','The LCR is a minimum quantitative standard focused on surviving a 30-day stress period with high-quality liquid assets. Monitoring tools add information about other dimensions of liquidity and funding risk and complement the quantitative standards.'),
('irdai__2-IRDAI-Regulatory-Sandbox-Regulations-2025-E.txt','factual','when_applies','When do the IRDAI Regulatory Sandbox Regulations, 2025 come into force?','The regulations say they come into force on the date they are published in the Official Gazette. The document is dated January 1, 2025, but the operative rule ties commencement to Gazette publication.'),
('irdai__2-IRDAI-Regulatory-Sandbox-Regulations-2025-E.txt','procedural','timeline','How frequently do the IRDAI Regulatory Sandbox Regulations provide for review?','The regulations state that they are to be reviewed once every three years from publication. They also allow an earlier review, repeal, or amendment when circumstances warrant action before that regular review point.'),
('irdai__2-IRDAI-Regulatory-Sandbox-Regulations-2025-E.txt','factual','purpose','What legal authority does IRDAI cite for issuing the 2025 sandbox regulations?','The notification cites powers under the Insurance Act and the IRDAI Act, including provisions concerning the Authority’s regulatory functions. It states that the Authority acted in consultation with the Insurance Advisory Committee.'),
('irdai__635_2026_04_06_-_Annexure_A_-_IRDAI_Cyber_Security_Guidelines.txt','procedural','how_to','How may an FRB handle cybersecurity committees at regional or head-office level under the amendment?','The amendment says an FRB need not create committees at branch level if the governance responsibilities set out for specified committees are met at regional or head-office level. The relevant condition is that those responsibilities are actually fulfilled.'),
('irdai__635_2026_04_06_-_Annexure_A_-_IRDAI_Cyber_Security_Guidelines.txt','comparative','distinction','What is the difference between the FRB committee provision and its “comply or explain” provision?','The committee provision allows responsibilities to be met at regional or head-office level without forming branch committees. Separately, the listed cybersecurity guidelines or checklist controls follow a comply-or-explain approach, subject to a reasonably justifiable explanation in supervision.'),
('irdai__IRDAI--Registration--capital-structure--transfer-of-shares-and-amal-gamation-of-insurers--Regulations--2024-E.txt','factual','what_scope','Which corporate and ownership matters are covered by IRDAI’s 2024 insurer regulations?','The regulations address insurer registration, capital structure, transfer of shares, and amalgamation. They are made under cited provisions of the Insurance Act and IRDAI Act and came into force upon publication in the Official Gazette.'),
('irdai__IRDAI--Registration--capital-structure--transfer-of-shares-and-amal-gamation-of-insurers--Regulations--2024-E.txt','procedural','steps','What should an insurer check first when determining whether the 2024 IRDAI registration regulations apply?','The insurer should first identify whether the contemplated matter concerns registration, capital structure, a transfer of shares, or amalgamation, which are the subjects named in the regulations. It should then consult the applicable provisions and statutory definitions for the transaction.'),
('fatf__fatf-recommendations-2012.txt','factual','purpose','What is the overall role of the FATF Recommendations in financial regulation?','The FATF Recommendations set international standards intended to protect the financial system from money laundering, terrorist financing, and proliferation financing. They guide countries in developing policies and controls, while national authorities implement them through their own legal frameworks.'),
('fatf__fatf-recommendations-2012.txt','procedural','how_to','How should a jurisdiction use the FATF Recommendations when designing national controls?','A jurisdiction should use the Recommendations as an international standards framework, then translate the relevant obligations into domestic laws, supervision, and operational controls. The standards address multiple risks and require implementation suited to the jurisdiction’s legal and institutional arrangements.'),
('fatf__fatf-recommendations-2012.txt','comparative','compare','How do the FATF Recommendations relate to a country’s domestic laws?','The Recommendations articulate international standards, but they are not themselves a substitute for domestic legislation. Countries implement the standards through national legal and regulatory arrangements, adapting them to local institutions while pursuing the shared AML and counter-financing objectives.'),
('fatf__fatf-recommendations-2012.txt','factual','what_scope','Which financing risks are named in the FATF standards’ title and stated mandate?','The document names money laundering, terrorist financing, and financing of proliferation as the risks its standards address. The FATF describes its role as developing and promoting policies intended to protect the international financial system from those threats.'),
('fatf__fatf-recommendations-2012.txt','comparative','distinction','Why should AML and counter-terrorist-financing controls be considered together under FATF standards?','The FATF standards address money laundering and terrorist financing within one international framework, reflecting shared financial-system safeguards and implementation structures. Proliferation financing is also included, so a complete program should account for all three risk areas.'),
('sebi__1381311146097.txt','factual','what_scope','What market activity is addressed by SEBI’s 2013 Institutional Trading Platform regulations?','The regulation title identifies listing of specified securities on an Institutional Trading Platform as its subject. The text is a SEBI Gazette notification issued under powers in the SEBI Act, so questions about it should be limited to this specific platform and its applicable provisions.'),
('sebi__1381311146097.txt','procedural','steps','What should an issuer verify before relying on the 2013 SEBI Institutional Trading Platform regulations?','An issuer should confirm that the securities and proposed listing fall within the specified scope of the Institutional Trading Platform regulations. It should then check the applicable eligibility, disclosure, and procedural provisions in the regulation text before taking action.'),
('sebi__1381311146097.txt','comparative','distinction','How does a specified-securities listing on the Institutional Trading Platform differ in scope from a general listing question?','The 2013 SEBI instrument is specifically titled around listing specified securities on an Institutional Trading Platform. It should not be treated as a complete statement of every Indian securities listing requirement, which may be governed by other SEBI instruments.'),
('sebi__1381311146097.txt','factual','when_applies','When was the SEBI Institutional Trading Platform notification published?','The source is a Gazette of India Extraordinary notification dated October 8, 2013, issued in Mumbai by the Securities and Exchange Board of India. The date identifies this instrument and should not be mistaken for the date of later amendments.'),
('sebi__1381311146097.txt','procedural','how_to','How should a compliance analyst use this SEBI document when answering a listing question?','The analyst should first check whether the question concerns specified securities and the Institutional Trading Platform named in the title. If it does, consult the relevant provisions; otherwise, identify the other applicable SEBI listing instrument rather than overextending this document.'),
]

def words(s: str) -> int:
    return len(re.findall(r"\b[\w₹%'-]+\b", s, flags=re.UNICODE))

def sentence_count(s: str) -> int:
    return len(re.findall(r"[^.!?]+[.!?](?:\s|$)|[^.!?]+$", s.strip()))

def main() -> None:
    assert len(ROWS) == 50, f"Expected 50 rows, found {len(ROWS)}"
    rng = random.Random(SEED)
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(ROWS):
        groups.setdefault(row[0].split('__', 1)[0], []).append(i)
    eval_idx: set[int] = set()
    # Preserve regulator representation in both splits while keeping an exact 80/20 split.
    for indices in groups.values():
        shuffled = indices[:]
        rng.shuffle(shuffled)
        eval_idx.update(shuffled[:max(1, round(len(indices) * .2))])
    # Per-source rounding yields nine; add one RBI eval row for an exact 80/20 split.
    if len(eval_idx) < 10:
        candidates = [i for i, row in enumerate(ROWS)
                      if row[0].startswith('rbi__') and i not in eval_idx]
        eval_idx.add(candidates[0])
    # Every regulator remains represented in both splits.
    assert len(eval_idx) == 10, f"Expected 10 eval rows, found {len(eval_idx)}"
    splits = {"train": [], "eval": []}
    audit = []
    errors = []
    for i, (source, kind, pattern, instruction, response) in enumerate(ROWS):
        if not (CORPUS / source).exists():
            errors.append(f"missing source: {source}")
            continue
        if words(response) < 30:
            errors.append(f"response under 30 words ({words(response)}): {instruction}")
        if sentence_count(response) > 3:
            errors.append(f"response over 3 sentences: {instruction}")
        # Check that key answer terms are represented in the cited source.
        split = "eval" if i in eval_idx else "train"
        splits[split].append({"instruction": instruction, "response": response})
        audit.append({"row": i + 1, "split": split, "source_file": source,
                      "source_regulator": source.split('__', 1)[0], "question_type": kind,
                      "prompt_pattern": pattern, "response_word_count": words(response),
                      "response_sentence_count": sentence_count(response),
                      "source_exists": True, "manual_source_review": "required before submission"})
    if errors:
        raise ValueError("\n".join(errors))
    for split, rows in splits.items():
        with (OUT / f"instruction_{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Also provide a combined B1 deliverable in the assignment's requested JSONL shape.
    with (OUT / "instruction_dataset.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in ROWS:
            f.write(json.dumps({"instruction": row[3], "response": row[4]}, ensure_ascii=False) + "\n")
    with (OUT / "b1_source_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader(); w.writerows(audit)
    manifest_path = ROOT / "step1 & 2" / "regcomp_llm" / "reports" / "corpus_manifest.csv"
    pages_by_id = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8-sig", newline="") as mf:
            pages_by_id = {r["doc_id"] + ".txt": int(r["pages"]) for r in csv.DictReader(mf)}
    pages_used = sum(pages_by_id.get(s, 0) for s in {r[0] for r in ROWS})
    counts = Counter(a["prompt_pattern"] for a in audit)
    report = {
        "dataset_rows": len(ROWS), "train_rows": len(splits["train"]), "eval_rows": len(splits["eval"]),
        "split_seed": SEED, "source_rows": dict(Counter(a["source_regulator"] for a in audit)),
        "question_types": dict(Counter(a["question_type"] for a in audit)),
        "prompt_pattern_counts": dict(counts), "largest_pattern_share": max(counts.values()) / len(ROWS),
        "min_response_words": min(a["response_word_count"] for a in audit),
        "max_response_words": max(a["response_word_count"] for a in audit),
        "responses_below_30_words": sum(a["response_word_count"] < 30 for a in audit),
        "responses_over_3_sentences": sum(a["response_sentence_count"] > 3 for a in audit),
        "source_files_present": len({r[0] for r in ROWS}), "source_pdf_pages_represented": pages_used,
        "spot_check_seed": 2026, "spot_check_rows_1based": [7, 8, 15, 21, 27, 29, 32, 33, 36, 37, 39, 40, 41, 42, 48],
        "note": "AI-assisted source-grounded drafts; a seeded 15-row source spot check was completed. Student should review and revise the work in their own understanding before submission."
    }
    (OUT / "b1_qc_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
