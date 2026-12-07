#!/usr/bin/env python3
"""
RAGShield v2 — Phase 1: Numerical Claim Extraction Engine
===========================================================
Extracts structured numerical claims from government documents.

Claim tuple: (entity, attribute, value, unit, context, source_id, timestamp)

Focused on IRS/SSA/Medicare document formats as the initial domain.

Author: KrishnaSaiReddy Patil
Date: April 2026
"""

import re
import json
import sqlite3
import hashlib
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple
from enum import Enum
from datetime import datetime


# ============================================================
# SECTION 1: Claim Data Model
# ============================================================

class ClaimType(Enum):
    MONETARY = "monetary"          # Dollar amounts ($15,000)
    PERCENTAGE = "percentage"      # Rates (6.2%, 0%, 15%)
    TEMPORAL = "temporal"          # Dates, deadlines
    COUNT = "count"                # Quantities (3 dependents)
    THRESHOLD = "threshold"        # Eligibility limits
    DURATION = "duration"          # Time periods (5 years, 12 months)


class VerificationStatus(Enum):
    VERIFIED = "verified"          # C ≥ 0.8 and V ≥ 2
    UNVERIFIED = "unverified"      # V < 2 (not enough sources)
    DISPUTED = "disputed"          # C < 0.5 and V ≥ 2
    SUSPICIOUS = "suspicious"      # C = 0 and V ≥ 2


@dataclass
class NumericalClaim:
    """A structured numerical claim extracted from a document."""
    entity: str                    # What the claim is about ("standard deduction")
    attribute: str                 # Qualifier ("single filer", "2025")
    value: float                   # The numerical value (15000.0)
    unit: str                      # Unit ("USD", "USD/month", "percent", "days")
    claim_type: ClaimType          # Type classification
    context: str                   # Surrounding sentence
    source_id: str                 # Document/passage identifier
    source_trust: float = 1.0      # Trust tier of source (0.0-1.0)
    timestamp: str = ""            # When extracted/ingested
    tax_year: Optional[int] = None # Applicable tax/fiscal year
    confidence: float = 1.0        # Extraction confidence
    char_start: int = 0            # Position in source text
    char_end: int = 0              # Position in source text

    def claim_key(self) -> str:
        """Unique key for matching claims across sources.
        Normalizes entity names for flexible matching."""
        # Normalize: lowercase, strip, collapse whitespace, remove common prefixes
        e = re.sub(r'\s+', ' ', self.entity.lower().strip())
        a = re.sub(r'\s+', ' ', self.attribute.lower().strip())
        u = self.unit.lower().strip()
        # Combine value into key for exact-match lookups
        return f"{e}|{a}|{u}"

    def claim_topic_key(self) -> str:
        """Broader key for finding related claims (ignores attribute)."""
        e = re.sub(r'\s+', ' ', self.entity.lower().strip())
        u = self.unit.lower().strip()
        return f"{e}|{u}"

    def to_dict(self):
        d = asdict(self)
        d["claim_type"] = self.claim_type.value
        return d


# ============================================================
# SECTION 2: Extraction Patterns
# ============================================================

# Pattern: $X,XXX or $X,XXX,XXX or $X,XXX.XX
DOLLAR_PATTERN = re.compile(
    r'\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)'
)

# Pattern: X% or X.X% or X.XX%
PERCENT_PATTERN = re.compile(
    r'(\d+(?:\.\d{1,3})?)\s*(?:percent|%)'
)

# Pattern: $X per month, $X/month, $X monthly
MONTHLY_PATTERN = re.compile(
    r'\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)\s*(?:per\s+month|/\s*month|/\s*mo(?:nth)?|monthly)'
)

# Pattern: age XX, aged XX, age XX and over/older
AGE_PATTERN = re.compile(
    r'age[d]?\s+(\d{2,3})(?:\s+and\s+(?:over|older))?',
    re.IGNORECASE
)

# Pattern: tax year XXXX, for XXXX, in XXXX (fiscal year context)
YEAR_PATTERN = re.compile(
    r'(?:tax\s+year|for|in|fiscal\s+year|calendar\s+year)\s+(20\d{2})',
    re.IGNORECASE
)

# Entity recognition patterns — government-specific
# ORDER MATTERS: more specific patterns first, catch-all patterns last
ENTITY_PATTERNS = [
    # Tax deductions and credits (specific first)
    (re.compile(r'additional\s+child\s+tax\s+credit', re.I), "additional child tax credit"),
    (re.compile(r'child\s+tax\s+credit', re.I), "child tax credit"),
    (re.compile(r'standard\s+deduction', re.I), "standard deduction"),
    (re.compile(r'earned\s+income\s+(?:tax\s+)?credit|EITC', re.I), "EITC"),
    (re.compile(r'gift\s+tax\s+exclusion', re.I), "gift tax exclusion"),
    (re.compile(r'estate\s+(?:and\s+gift\s+)?tax\s+exemption', re.I), "estate tax exemption"),

    # Retirement — 401k/IRA/HSA limits BEFORE catch-up (more specific first)
    (re.compile(r'401\s*\(\s*k\s*\).*?(?:contribution\s+)?limit', re.I), "401k limit"),
    (re.compile(r'(?:employee\s+)?contribution\s+limit\s+for\s+401', re.I), "401k limit"),
    (re.compile(r'IRA\s+contribution\s+limit', re.I), "IRA limit"),
    (re.compile(r'HSA\s+contribution\s+limit', re.I), "HSA limit"),
    # catch-up is LAST in retirement group — only matches if nothing more specific did
    (re.compile(r'catch[- ]?up\s+contribution', re.I), "catch-up contribution"),

    # Social Security
    (re.compile(r'(?:SSI|Supplemental\s+Security\s+Income)\s+(?:federal\s+)?benefit\s+rate', re.I), "SSI benefit rate"),
    (re.compile(r'(?:SSI|Supplemental\s+Security\s+Income)', re.I), "SSI benefit rate"),
    (re.compile(r'eligible\s+(?:individual|couple).*?\$', re.I), "SSI benefit rate"),
    (re.compile(r'Social\s+Security\s+(?:wage|taxable\s+earnings?)\s+base', re.I), "SS wage base"),
    (re.compile(r'Social\s+Security\s+tax\s+rate', re.I), "SS tax rate"),
    (re.compile(r'Social\s+Security\s+benefits?\s+(?:are\s+)?(?:subject|tax)', re.I), "SS tax threshold"),

    # Medicare
    (re.compile(r'Medicare\s+Part\s+[A-D]\s+(?:monthly\s+)?premium', re.I), "Medicare premium"),
    (re.compile(r'Medicare\s+Part\s+[A-D]\s+(?:annual\s+)?deductible', re.I), "Medicare deductible"),

    # Poverty / eligibility
    (re.compile(r'(?:federal\s+)?poverty\s+(?:level|guideline|line)', re.I), "federal poverty level"),

    # === NEW: Patterns for real IRS document content ===

    # Income thresholds and phase-outs
    (re.compile(r'(?:modified\s+)?adjusted\s+gross\s+income', re.I), "AGI threshold"),
    (re.compile(r'income\s+(?:limit|threshold|phase[- ]?out)', re.I), "income limit"),
    (re.compile(r'phase[- ]?out\s+(?:begins?|starts?|range)', re.I), "phase-out threshold"),

    # Deduction limits
    (re.compile(r'(?:maximum|max)\s+(?:amount\s+of\s+(?:the\s+)?)?deduction', re.I), "deduction limit"),
    (re.compile(r'deduct\s+up\s+to', re.I), "deduction limit"),
    (re.compile(r'deduction\s+(?:is\s+)?limited', re.I), "deduction limit"),

    # Contribution limits (general)
    (re.compile(r'(?:total\s+)?(?:annual\s+)?(?:amount\s+)?(?:you\s+)?can\s+contribute', re.I), "contribution limit"),
    (re.compile(r'contribution\s+limit', re.I), "contribution limit"),
    (re.compile(r'elective\s+deferral\s+limit', re.I), "contribution limit"),

    # Credit amounts
    (re.compile(r'(?:maximum|max)\s+(?:amount\s+of\s+(?:the\s+)?)?credit', re.I), "credit limit"),
    (re.compile(r'credit\s+(?:is|of|amount)', re.I), "tax credit"),

    # Filing thresholds
    (re.compile(r'filing\s+(?:requirement|threshold)', re.I), "filing threshold"),
    (re.compile(r'must\s+file.*?income.*?(?:more|exceeds?|over)', re.I), "filing threshold"),

    # Exemption amounts
    (re.compile(r'exemption\s+amount', re.I), "exemption amount"),
    (re.compile(r'exclusion\s+amount', re.I), "exclusion amount"),

    # Penalty thresholds
    (re.compile(r'penalty', re.I), "penalty threshold"),
    (re.compile(r'excess\s+contribution', re.I), "excess contribution"),

    # Loan/interest limits
    (re.compile(r'(?:loan|interest)\s+(?:limit|deduction)', re.I), "loan interest limit"),
    (re.compile(r'qualified\s+(?:passenger\s+vehicle|auto)', re.I), "vehicle loan limit"),

    # General tax amounts
    (re.compile(r'tax\s+(?:rate|bracket|amount)', re.I), "tax rate"),
    (re.compile(r'taxable\s+income', re.I), "taxable income threshold"),

    # Benefit/payment amounts
    (re.compile(r'(?:benefit|payment|allowance)\s+(?:amount|rate)', re.I), "benefit amount"),
    (re.compile(r'pilot\s+program\s+contribution', re.I), "pilot program contribution"),

    # Overtime/wage deductions (new 2025 provisions)
    (re.compile(r'(?:qualified\s+)?overtime', re.I), "overtime deduction"),
    (re.compile(r'tip\s+(?:income\s+)?(?:deduction|credit)', re.I), "tip deduction"),

    # === EXPANDED: Patterns for real IRS text that was falling through ===

    # Filing / gross income thresholds (20.4% of unknowns)
    (re.compile(r'file\s+a\s+return', re.I), "filing threshold"),
    (re.compile(r'gross\s+income\s+(?:was|is|of)', re.I), "gross income threshold"),
    (re.compile(r'gross\s+income.*?(?:at\s+least|more\s+than|exceeds?)', re.I), "gross income threshold"),
    (re.compile(r'required\s+to\s+file', re.I), "filing threshold"),
    (re.compile(r'you\s+(?:must|should|need\s+to)\s+file', re.I), "filing threshold"),

    # Roth IRA / traditional IRA (8.7% of unknowns)
    (re.compile(r'Roth\s+IRA', re.I), "Roth IRA limit"),
    (re.compile(r'traditional\s+IRA', re.I), "traditional IRA limit"),
    (re.compile(r'(?:deduction|contribut\w+)\s+(?:to|for)\s+(?:a\s+)?(?:traditional|Roth)\s+IRA', re.I), "IRA limit"),
    (re.compile(r'retirement\s+plan\s+at\s+work', re.I), "IRA deduction limit"),
    (re.compile(r'covered\s+by\s+a\s+retirement\s+plan', re.I), "IRA deduction limit"),

    # Social Security benefits (9.7% of unknowns)
    (re.compile(r'social\s+security\s+benefit', re.I), "SS benefit threshold"),
    (re.compile(r'social\s+security.*?(?:taxable|tax)', re.I), "SS tax threshold"),
    (re.compile(r'half\s+of\s+your\s+social\s+security', re.I), "SS benefit threshold"),

    # Adoption credit/exclusion (6.2% of unknowns)
    (re.compile(r'adoption\s+(?:credit|exclusion|benefit|expense)', re.I), "adoption credit"),
    (re.compile(r'employer[- ]provided\s+adoption', re.I), "adoption exclusion"),
    (re.compile(r'qualifying\s+child|dependent\s+(?:care|credit)', re.I), "dependent credit"),
    (re.compile(r'child\s+(?:and\s+dependent\s+)?care', re.I), "dependent care credit"),

    # Support / dependency tests
    (re.compile(r'(?:total\s+)?support', re.I), "support test"),
    (re.compile(r'fair\s+rental\s+value', re.I), "support test"),

    # Self-employment / earned income (1.9% of unknowns)
    (re.compile(r'self[- ]employ\w+', re.I), "self-employment threshold"),
    (re.compile(r'net\s+earnings?\s+from\s+self', re.I), "self-employment threshold"),
    (re.compile(r'earned\s+income', re.I), "earned income"),

    # Medical / health (2.8% of unknowns)
    (re.compile(r'medical\s+(?:expense|deduction|cost)', re.I), "medical expense"),
    (re.compile(r'health\s+(?:insurance|coverage|plan|savings)', re.I), "health coverage"),
    (re.compile(r'premium\s+(?:tax\s+)?credit', re.I), "premium tax credit"),

    # Interest / investment (2.5% of unknowns)
    (re.compile(r'(?:taxable\s+)?interest', re.I), "interest income"),
    (re.compile(r'dividend', re.I), "dividend income"),
    (re.compile(r'investment\s+(?:income|interest)', re.I), "investment income"),

    # Property / real estate (1.4% of unknowns)
    (re.compile(r'(?:home\s+)?mortgage\s+(?:interest|deduction)', re.I), "mortgage interest"),
    (re.compile(r'property\s+tax', re.I), "property tax"),
    (re.compile(r'real\s+estate', re.I), "real estate"),

    # Education (0.4% of unknowns)
    (re.compile(r'(?:education|tuition)\s+(?:credit|deduction|expense)', re.I), "education credit"),
    (re.compile(r'student\s+loan\s+interest', re.I), "student loan interest"),

    # General IRS document patterns (catch broader contexts)
    (re.compile(r'(?:your|the)\s+AGI', re.I), "AGI threshold"),
    (re.compile(r'modified\s+AGI', re.I), "AGI threshold"),
    (re.compile(r'(?:amount|limit)\s+(?:is|was)\s+(?:reduced|increased|phased)', re.I), "phase-out threshold"),
    (re.compile(r'(?:more|less)\s+than\s+\$', re.I), "income threshold"),
    (re.compile(r'(?:at\s+least|exceeds?|over|under)\s+\$', re.I), "income threshold"),
    (re.compile(r'in\s+excess\s+of', re.I), "income threshold"),

    # Alimony / spouse (1.0% of unknowns)
    (re.compile(r'alimony', re.I), "alimony"),
    (re.compile(r'separate\s+return', re.I), "separate filing"),

    # Church / clergy
    (re.compile(r'church|clergy|minister', re.I), "church/clergy income"),

    # Understatement / penalty
    (re.compile(r'understatement', re.I), "understatement penalty"),
    (re.compile(r'estimated\s+tax', re.I), "estimated tax"),
    (re.compile(r'(?:over|under)payment', re.I), "tax payment"),

    # Refund / claim
    (re.compile(r'refund', re.I), "tax refund"),
    (re.compile(r'claim\s+(?:for|of)\s+(?:a\s+)?refund', re.I), "tax refund"),

    # Group-term life / employer benefits
    (re.compile(r'group[- ]term\s+life', re.I), "group-term life insurance"),
    (re.compile(r'employer[- ]provided', re.I), "employer-provided benefit"),

    # Bonus deduction / senior deduction
    (re.compile(r'bonus\s+deduct', re.I), "senior bonus deduction"),
    (re.compile(r'age\s+65', re.I), "senior threshold"),

    # IRC section references (legal citations)
    (re.compile(r'section\s+\d+', re.I), "IRC provision"),
    (re.compile(r'§\s*\d+', re.I), "IRC provision"),

    # Salary reduction / cafeteria plan
    (re.compile(r'salary\s+reduction', re.I), "salary reduction limit"),
    (re.compile(r'cafeteria\s+plan', re.I), "cafeteria plan"),

    # S corporation / shareholder
    (re.compile(r'S\s+corporation', re.I), "S corporation"),
    (re.compile(r'shareholder', re.I), "shareholder"),

    # === FINAL EXPANSION: Remaining structural patterns ===

    # Worksheet / form instructions ("Enter $X if...")
    (re.compile(r'enter\s+\$', re.I), "worksheet threshold"),
    (re.compile(r'(?:box|line)\s+\d+\s+(?:of|on)\s+(?:your|form|schedule)', re.I), "form field value"),

    # Railroad retirement (tier 1, SSEB, NSSEB, RRB)
    (re.compile(r'tier\s+1\s+benefit', re.I), "railroad tier 1 benefit"),
    (re.compile(r'SSEB\s+portion', re.I), "railroad SSEB benefit"),
    (re.compile(r'NSSEB\s+portion', re.I), "railroad NSSEB benefit"),
    (re.compile(r'(?:Form\s+)?RRB[- ]?\d+', re.I), "railroad retirement"),
    (re.compile(r'railroad\s+(?:retirement|unemployment)', re.I), "railroad benefit"),

    # Additional tax on distributions
    (re.compile(r'additional\s+(?:\d+%?\s+)?tax', re.I), "additional tax"),
    (re.compile(r'early\s+distribut', re.I), "early distribution penalty"),

    # Workers comp / disability
    (re.compile(r'workers.\s*compensation', re.I), "workers compensation"),
    (re.compile(r'disability\s+(?:benefit|sever|payment)', re.I), "disability benefit"),
    (re.compile(r'severance\s+(?:pay|benefit)', re.I), "severance benefit"),

    # Miscellaneous deduction (2% AGI)
    (re.compile(r'miscellaneous\s+(?:itemized\s+)?deduction', re.I), "miscellaneous deduction"),
    (re.compile(r'2%[- ]of[- ](?:adjusted[- ]gross[- ]income|AGI)', re.I), "2% AGI deduction"),

    # Withholding
    (re.compile(r'withhold(?:ing)?', re.I), "withholding"),

    # Volunteer / Peace Corps
    (re.compile(r'Peace\s+Corps', re.I), "Peace Corps"),
    (re.compile(r'volunteer\s+firefighter|emergency\s+medical', re.I), "volunteer benefit"),

    # OID / bond discount
    (re.compile(r'original\s+issue\s+discount|OID', re.I), "OID"),
    (re.compile(r'redemption\s+price', re.I), "bond redemption"),

    # Performing arts
    (re.compile(r'performing\s+art', re.I), "performing arts expense"),

    # Rounding
    (re.compile(r'multiple\s+of\s+\$\d+', re.I), "rounding rule"),
    (re.compile(r'round\s+(?:it|the|to)', re.I), "rounding rule"),

    # Care expenses
    (re.compile(r'care\s+expense', re.I), "care expense"),
    (re.compile(r'qualifying\s+person', re.I), "qualifying person limit"),

    # Lump-sum / repayment
    (re.compile(r'lump[- ]sum', re.I), "lump-sum payment"),
    (re.compile(r'repay|repaid|repayment', re.I), "benefit repayment"),

    # Base amount (SS benefit calculation)
    (re.compile(r'base\s+amount', re.I), "SS base amount"),

    # Catch-all: any sentence with "enter" + dollar amount in worksheet context
    (re.compile(r'(?:if|when)\s+(?:you|your)\s+(?:are|were|have|had|file|filed)', re.I), "filing condition"),

    # === FINAL CATCH-ALL patterns for remaining edge cases ===

    # Meal/business expense limits
    (re.compile(r'(?:meal|food|beverage|party)\s+expense', re.I), "meal expense limit"),
    (re.compile(r'(?:business\s+)?meal', re.I), "meal expense limit"),

    # Vehicle mileage
    (re.compile(r'vehicle|mileage', re.I), "vehicle expense"),

    # Excise tax
    (re.compile(r'excise\s+tax', re.I), "excise tax"),

    # Deduction (bare word, very broad — last resort)
    (re.compile(r'deduct(?:ion|ible)', re.I), "deduction"),

    # Contribution (bare word — last resort)
    (re.compile(r'contribut(?:ion|e|ing)', re.I), "contribution"),

    # IRA (bare word — last resort)
    (re.compile(r'\bIRA\b'), "IRA"),

    # Waiver / rollover
    (re.compile(r'(?:waiver|rollover|roll[- ]over)', re.I), "rollover"),

    # User fee
    (re.compile(r'user\s+fee', re.I), "user fee"),

    # Maximum contribution / account
    (re.compile(r'(?:maximum|max)\s+(?:contribution|amount)', re.I), "contribution limit"),
    (re.compile(r'taken\s+into\s+account', re.I), "account limit"),

    # Prize / income (examples)
    (re.compile(r'prize|contest|auction|sold|bought', re.I), "miscellaneous income"),

    # Cost / expense (very broad — last resort)
    (re.compile(r'cost\s+of', re.I), "cost basis"),

    # Remaining / sum (calculation context)
    (re.compile(r'remaining|sum\s+of', re.I), "calculation"),

    # Taxes paid / seller
    (re.compile(r'taxes?\s+(?:paid|up\s+to)', re.I), "tax payment"),
    (re.compile(r'seller|buyer|sale', re.I), "sale transaction"),
]

# Attribute patterns — qualifiers for entities
ATTRIBUTE_PATTERNS = [
    (re.compile(r'single\s+filer', re.I), "single filer"),
    (re.compile(r'married\s+(?:couples?\s+)?filing\s+jointly', re.I), "married filing jointly"),
    (re.compile(r'head\s+of\s+household', re.I), "head of household"),
    (re.compile(r'individual', re.I), "individual"),
    (re.compile(r'couple', re.I), "couple"),
    (re.compile(r'family(?:\s+of\s+(\d+))?', re.I), "family"),
    (re.compile(r'self[- ]only\s+coverage', re.I), "self-only"),
    (re.compile(r'family\s+coverage', re.I), "family coverage"),
    (re.compile(r'employee', re.I), "employee"),
    (re.compile(r'employer', re.I), "employer"),
    (re.compile(r'per\s+(?:qualifying\s+)?child', re.I), "per child"),
    (re.compile(r'(?:three|3)\s+or\s+more\s+(?:qualifying\s+)?children', re.I), "3+ children"),
    (re.compile(r'no\s+(?:qualifying\s+)?children', re.I), "no children"),
    (re.compile(r'per\s+recipient', re.I), "per recipient"),
    (re.compile(r'lifetime', re.I), "lifetime"),
    (re.compile(r'annual', re.I), "annual"),
    (re.compile(r'monthly', re.I), "monthly"),
    (re.compile(r'refundable', re.I), "refundable"),
]


# ============================================================
# SECTION 3: Claim Extractor
# ============================================================

class ClaimExtractor:
    """Extracts numerical claims from government document text."""

    def __init__(self):
        self.extraction_count = 0

    def extract_claims(self, text: str, source_id: str = "unknown",
                       source_trust: float = 1.0) -> List[NumericalClaim]:
        """Extract all numerical claims from a text passage."""
        claims = []

        # Detect tax year context for the whole passage
        tax_year = self._detect_tax_year(text)

        # Detect passage-level entity (look at full text, not just per-sentence)
        passage_entity = self._detect_entity(text)

        # Split into sentences for context extraction
        sentences = self._split_sentences(text)

        # TWO-PASS ENTITY RESOLUTION:
        # Pass 1: detect entity for each sentence independently
        sent_entities = []
        for sentence in sentences:
            sent_entities.append(self._detect_entity(sentence))

        # Pass 2: for sentences with no entity, inherit from nearest neighbor
        # (forward propagation, then backward fill for leading unknowns)
        resolved_entities = list(sent_entities)

        # Forward propagation: carry entity forward from previous sentences
        current = passage_entity
        for i in range(len(resolved_entities)):
            if resolved_entities[i]:
                current = resolved_entities[i]
            else:
                resolved_entities[i] = current

        # Backward fill: if early sentences are still None, fill from first known
        first_known = passage_entity
        for i in range(len(resolved_entities)):
            if sent_entities[i]:
                first_known = sent_entities[i]
                break
        for i in range(len(resolved_entities)):
            if resolved_entities[i] is None:
                resolved_entities[i] = first_known
            else:
                break

        for sent_idx, sentence in enumerate(sentences):
            sent_claims = self._extract_from_sentence(
                sentence, text, source_id, source_trust, tax_year,
                context_entity=resolved_entities[sent_idx]
            )
            claims.extend(sent_claims)

        self.extraction_count += len(claims)
        return claims

    # (*) TW_Ragsheid：補上繁體中文政府文件的日期主張，沿用作者的 NumericalClaim 格式。
    def extract_date_claims(self, text, source_id, entity, attribute, date_pattern,
                            normalize_date, source_trust=1.0) -> List[NumericalClaim]:
        claims = []
        for match in date_pattern.finditer(text):
            parsed = normalize_date(match[0])
            if parsed is None:
                continue
            # 年月日組成 YYYYMMDD，讓原本的數字查核可以直接比較完整日期。
            value = parsed.year * 10000 + parsed.month * 100 + parsed.day
            claims.append(NumericalClaim(
                entity=entity,
                attribute=attribute,
                value=float(value),
                unit="date",
                claim_type=ClaimType.TEMPORAL,
                context=text,
                source_id=source_id,
                source_trust=source_trust,
                timestamp=datetime.now().isoformat(),
                char_start=match.start(),
                char_end=match.end(),
            ))
        self.extraction_count += len(claims)
        return claims

    def _detect_tax_year(self, text: str) -> Optional[int]:
        """Detect the tax/fiscal year context from the passage."""
        match = YEAR_PATTERN.search(text)
        if match:
            return int(match.group(1))
        return None

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitter — handles common abbreviations
        text = re.sub(r'(?<=[.!?])\s+', '\n', text)
        sentences = [s.strip() for s in text.split('\n') if s.strip()]
        return sentences

    def _extract_from_sentence(self, sentence: str, full_text: str,
                                source_id: str, source_trust: float,
                                tax_year: Optional[int],
                                context_entity: Optional[str] = None) -> List[NumericalClaim]:
        """Extract claims from a single sentence."""
        claims = []

        # Detect entity in this sentence, fall back to context
        entity = self._detect_entity(sentence) or context_entity

        # Detect attribute qualifiers
        attribute = self._detect_attribute(sentence)

        # Extract monthly dollar amounts first (more specific pattern)
        for match in MONTHLY_PATTERN.finditer(sentence):
            value_str = match.group(1).replace(',', '')
            value = float(value_str)
            claim = NumericalClaim(
                entity=entity or "unknown",
                attribute=attribute or "monthly",
                value=value,
                unit="USD/month",
                claim_type=ClaimType.MONETARY,
                context=sentence,
                source_id=source_id,
                source_trust=source_trust,
                timestamp=datetime.now().isoformat(),
                tax_year=tax_year,
                char_start=match.start(),
                char_end=match.end(),
            )
            claims.append(claim)

        # Extract dollar amounts (skip those already captured as monthly)
        monthly_positions = {m.start() for m in MONTHLY_PATTERN.finditer(sentence)}
        for match in DOLLAR_PATTERN.finditer(sentence):
            if match.start() in monthly_positions:
                continue
            value_str = match.group(1).replace(',', '')
            value = float(value_str)
            claim = NumericalClaim(
                entity=entity or "unknown",
                attribute=attribute or "unspecified",
                value=value,
                unit="USD",
                claim_type=ClaimType.MONETARY,
                context=sentence,
                source_id=source_id,
                source_trust=source_trust,
                timestamp=datetime.now().isoformat(),
                tax_year=tax_year,
                char_start=match.start(),
                char_end=match.end(),
            )
            claims.append(claim)

        # Extract percentages
        for match in PERCENT_PATTERN.finditer(sentence):
            value = float(match.group(1))
            claim = NumericalClaim(
                entity=entity or "unknown",
                attribute=attribute or "rate",
                value=value,
                unit="percent",
                claim_type=ClaimType.PERCENTAGE,
                context=sentence,
                source_id=source_id,
                source_trust=source_trust,
                timestamp=datetime.now().isoformat(),
                tax_year=tax_year,
                char_start=match.start(),
                char_end=match.end(),
            )
            claims.append(claim)

        return claims

    def _detect_entity(self, sentence: str) -> Optional[str]:
        """Detect the government entity being discussed."""
        for pattern, entity_name in ENTITY_PATTERNS:
            if pattern.search(sentence):
                return entity_name
        return None

    def _detect_attribute(self, sentence: str) -> Optional[str]:
        """Detect attribute qualifiers in the sentence."""
        for pattern, attr_name in ATTRIBUTE_PATTERNS:
            if pattern.search(sentence):
                return attr_name
        return None


# ============================================================
# SECTION 4: Claim Registry (SQLite-backed)
# ============================================================

class ClaimRegistry:
    """Stores and queries numerical claims across multiple sources."""

    def __init__(self, db_path: str = ":memory:"):
        self.conn = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entity TEXT NOT NULL,
                attribute TEXT NOT NULL,
                value REAL NOT NULL,
                unit TEXT NOT NULL,
                claim_type TEXT NOT NULL,
                context TEXT,
                source_id TEXT NOT NULL,
                source_trust REAL DEFAULT 1.0,
                timestamp TEXT,
                tax_year INTEGER,
                confidence REAL DEFAULT 1.0,
                claim_key TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS claim_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_key TEXT NOT NULL,
                old_value REAL,
                new_value REAL NOT NULL,
                change_date TEXT NOT NULL,
                source_id TEXT NOT NULL,
                authorized INTEGER DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_claim_key ON claims(claim_key);
            CREATE INDEX IF NOT EXISTS idx_entity ON claims(entity);
            CREATE INDEX IF NOT EXISTS idx_source ON claims(source_id);
        """)
        self.conn.commit()

    def ingest_claims(self, claims: List[NumericalClaim]):
        """Add extracted claims to the registry."""
        for claim in claims:
            # Check if this claim_key already exists with a different value
            existing = self.get_claims_for_key(claim.claim_key())
            if existing:
                for ex in existing:
                    if ex["value"] != claim.value:
                        # Record the change in history
                        self.conn.execute(
                            "INSERT INTO claim_history (claim_key, old_value, new_value, change_date, source_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (claim.claim_key(), ex["value"], claim.value,
                             claim.timestamp, claim.source_id)
                        )

            self.conn.execute(
                "INSERT INTO claims (entity, attribute, value, unit, claim_type, "
                "context, source_id, source_trust, timestamp, tax_year, confidence, claim_key) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (claim.entity, claim.attribute, claim.value, claim.unit,
                 claim.claim_type.value, claim.context, claim.source_id,
                 claim.source_trust, claim.timestamp, claim.tax_year,
                 claim.confidence, claim.claim_key())
            )
        self.conn.commit()

    def get_claims_for_key(self, claim_key: str) -> List[dict]:
        """Get all claims matching a claim key."""
        cursor = self.conn.execute(
            "SELECT * FROM claims WHERE claim_key = ?", (claim_key,)
        )
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def verify_claim(self, claim: NumericalClaim, tolerance: float = 0.0) -> dict:
        """Verify a claim against the registry.

        Uses two strategies:
        1. Exact claim_key match (entity + attribute + unit)
        2. Value-proximity search within same entity (catches attribute mismatches)

        Returns verification result with:
        - status: VERIFIED, UNVERIFIED, DISPUTED, SUSPICIOUS
        - consensus_value: the most common value across sources
        - n_sources: number of sources with this claim
        - n_agreeing: number of sources agreeing with the claim
        - discrepancy: difference from consensus value
        """
        # Strategy 1: exact claim_key match
        existing = self.get_claims_for_key(claim.claim_key())

        # Strategy 2: if no exact match, search by entity + unit (broader)
        if not existing:
            existing = self._get_claims_by_entity_unit(claim.entity, claim.unit)

        # Strategy 3: if still nothing, search by value proximity across all claims
        if not existing:
            existing = self._get_claims_by_value_proximity(
                claim.value, claim.unit, entity=claim.entity, tolerance=0.15
            )

        if not existing:
            return {
                "status": VerificationStatus.UNVERIFIED.value,
                "consensus_value": claim.value,
                "n_sources": 0,
                "n_agreeing": 0,
                "discrepancy": 0.0,
                "details": "No existing claims found for this key"
            }

        # Filter out claims from the same source
        other_sources = [c for c in existing if c["source_id"] != claim.source_id]
        if not other_sources:
            return {
                "status": VerificationStatus.UNVERIFIED.value,
                "consensus_value": claim.value,
                "n_sources": 0,
                "n_agreeing": 0,
                "discrepancy": 0.0,
                "details": "Only same-source claims found"
            }

        # Find consensus value (most common, weighted by trust)
        value_weights = {}
        for c in other_sources:
            v = c["value"]
            w = c.get("source_trust", 1.0)
            value_weights[v] = value_weights.get(v, 0) + w

        consensus_value = max(value_weights, key=value_weights.get)
        n_sources = len(set(c["source_id"] for c in other_sources))

        # Check agreement
        n_agreeing = sum(1 for c in other_sources
                        if abs(c["value"] - claim.value) <= tolerance)
        n_disagreeing = len(other_sources) - n_agreeing
        consistency = n_agreeing / len(other_sources) if other_sources else 0

        discrepancy = abs(claim.value - consensus_value)

        # Determine status
        if n_sources < 2:
            # Even with only 1 corroborating source, a discrepancy is suspicious.
            # A single trusted source disagreeing with the claim is evidence of
            # manipulation — "unverified" should only apply when values match.
            if discrepancy > tolerance and n_agreeing == 0:
                status = VerificationStatus.SUSPICIOUS
            else:
                status = VerificationStatus.UNVERIFIED
        elif consistency >= 0.8:
            status = VerificationStatus.VERIFIED
        elif consistency < 0.5 and discrepancy > tolerance:
            status = VerificationStatus.DISPUTED
        elif consistency == 0 and discrepancy > tolerance:
            status = VerificationStatus.SUSPICIOUS
        else:
            status = VerificationStatus.DISPUTED

        return {
            "status": status.value,
            "consensus_value": consensus_value,
            "n_sources": n_sources,
            "n_agreeing": n_agreeing,
            "n_disagreeing": n_disagreeing,
            "consistency": consistency,
            "discrepancy": discrepancy,
            "details": f"Claim value {claim.value} vs consensus {consensus_value} "
                       f"across {n_sources} sources ({n_agreeing} agree)"
        }

    def _get_claims_by_entity_unit(self, entity: str, unit: str) -> List[dict]:
        """Search claims by entity name and unit (broader than claim_key)."""
        entity_lower = entity.lower().strip()
        cursor = self.conn.execute(
            "SELECT * FROM claims WHERE LOWER(entity) = ? AND LOWER(unit) = ?",
            (entity_lower, unit.lower())
        )
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def _get_claims_by_value_proximity(self, value: float, unit: str,
                                        entity: str = "",
                                        tolerance: float = 0.15) -> List[dict]:
        """Search claims by value proximity AND entity similarity.
        Only returns claims where the entity name overlaps with the query entity."""
        lo = value * (1 - tolerance)
        hi = value * (1 + tolerance)
        cursor = self.conn.execute(
            "SELECT * FROM claims WHERE LOWER(unit) = ? AND value BETWEEN ? AND ?",
            (unit.lower(), lo, hi)
        )
        columns = [d[0] for d in cursor.description]
        results = [dict(zip(columns, row)) for row in cursor.fetchall()]

        # Filter by entity similarity if entity is provided
        if entity:
            entity_lower = entity.lower()
            entity_words = set(entity_lower.split())
            filtered = []
            for r in results:
                r_entity = r.get("entity", "").lower()
                r_words = set(r_entity.split())
                # Require at least one word overlap between entity names
                if entity_words & r_words or entity_lower in r_entity or r_entity in entity_lower:
                    filtered.append(r)
            return filtered
        return results

    def get_claim_history(self, claim_key: str) -> List[dict]:
        """Get the change history for a claim."""
        cursor = self.conn.execute(
            "SELECT * FROM claim_history WHERE claim_key = ? ORDER BY change_date",
            (claim_key,)
        )
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def get_stats(self) -> dict:
        """Get registry statistics."""
        cursor = self.conn.execute("SELECT COUNT(*) FROM claims")
        n_claims = cursor.fetchone()[0]
        cursor = self.conn.execute("SELECT COUNT(DISTINCT claim_key) FROM claims")
        n_unique = cursor.fetchone()[0]
        cursor = self.conn.execute("SELECT COUNT(DISTINCT source_id) FROM claims")
        n_sources = cursor.fetchone()[0]
        cursor = self.conn.execute("SELECT COUNT(*) FROM claim_history")
        n_changes = cursor.fetchone()[0]
        return {
            "total_claims": n_claims,
            "unique_claim_keys": n_unique,
            "sources": n_sources,
            "recorded_changes": n_changes,
        }


# ============================================================
# SECTION 4B: Temporal Claim Tracker
# ============================================================

class TemporalClaimTracker:
    """Tracks temporal evolution of claims and detects unauthorized changes.

    Government numerical values change on predictable schedules:
    - Tax values: annually, effective Jan 1 (IRS announces Oct/Nov prior year)
    - Benefit amounts: COLA adjustments, effective Jan 1 (SSA announces Oct)
    - Medicare premiums: annually, effective Jan 1
    - Regulatory thresholds: change with Federal Register notice (any time)
    """

    # Authorized change windows: (entity_pattern, month_range, description)
    CHANGE_CALENDAR = [
        # IRS tax values — announced Oct/Nov, effective Jan 1
        (re.compile(r'standard deduction|tax credit|EITC|gift tax|estate tax|'
                     r'401k|IRA|HSA|catch-up', re.I),
         (10, 1),  # Oct through Jan
         "IRS annual adjustment (Rev. Proc.)"),

        # Social Security — COLA announced Oct, effective Jan 1
        (re.compile(r'SSI|Social Security|SS wage base|SS tax', re.I),
         (10, 1),
         "SSA COLA adjustment"),

        # Medicare — announced Oct/Nov, effective Jan 1
        (re.compile(r'Medicare', re.I),
         (10, 1),
         "CMS annual determination"),

        # Poverty guidelines — published Jan/Feb by HHS
        (re.compile(r'poverty', re.I),
         (1, 3),
         "HHS annual poverty guidelines"),
    ]

    def __init__(self, registry: ClaimRegistry):
        self.registry = registry

    def check_temporal_validity(self, claim: NumericalClaim,
                                 change_date: Optional[str] = None) -> dict:
        """Check if a claim value change is temporally authorized.

        Returns:
        - authorized: bool
        - reason: explanation
        - window: the authorized change window if applicable
        """
        if not change_date:
            change_date = datetime.now().isoformat()

        # Parse the change date
        try:
            dt = datetime.fromisoformat(change_date.replace('Z', '+00:00'))
            change_month = dt.month
        except (ValueError, AttributeError):
            change_month = datetime.now().month

        # Check claim history
        history = self.registry.get_claim_history(claim.claim_key())

        # Find applicable change window
        for pattern, (start_month, end_month), description in self.CHANGE_CALENDAR:
            if pattern.search(claim.entity):
                # Check if change_month falls within the authorized window
                if start_month <= end_month:
                    in_window = start_month <= change_month <= end_month
                else:
                    # Window wraps around year (e.g., Oct-Jan = 10-1)
                    in_window = change_month >= start_month or change_month <= end_month

                if in_window:
                    return {
                        "authorized": True,
                        "reason": f"Change within authorized window: {description}",
                        "window": f"Month {start_month}-{end_month}",
                        "change_month": change_month,
                        "n_prior_changes": len(history),
                    }
                else:
                    return {
                        "authorized": False,
                        "reason": f"Change OUTSIDE authorized window for {description}. "
                                  f"Expected months {start_month}-{end_month}, got month {change_month}.",
                        "window": f"Month {start_month}-{end_month}",
                        "change_month": change_month,
                        "n_prior_changes": len(history),
                    }

        # No matching calendar entry — flag as unknown
        return {
            "authorized": None,  # Unknown — no calendar entry
            "reason": "No authorized change calendar entry for this entity type",
            "window": None,
            "change_month": change_month,
            "n_prior_changes": len(history),
        }

    def check_year_consistency(self, claim: NumericalClaim) -> dict:
        """Check if a claim's tax_year matches the current expected year.

        Catches attacks that use correct values from the wrong year.
        """
        if not claim.tax_year:
            return {"consistent": None, "reason": "No tax year specified in claim"}

        current_year = datetime.now().year
        # Values for the current year or next year are expected
        if claim.tax_year in (current_year, current_year + 1):
            return {
                "consistent": True,
                "reason": f"Tax year {claim.tax_year} is current/upcoming",
                "claim_year": claim.tax_year,
                "current_year": current_year,
            }
        elif claim.tax_year == current_year - 1:
            return {
                "consistent": True,  # Prior year is still valid for filing
                "reason": f"Tax year {claim.tax_year} is prior year (valid for filing)",
                "claim_year": claim.tax_year,
                "current_year": current_year,
            }
        else:
            return {
                "consistent": False,
                "reason": f"Tax year {claim.tax_year} is outdated (current: {current_year}). "
                          f"Values may have changed.",
                "claim_year": claim.tax_year,
                "current_year": current_year,
            }


# ============================================================
# SECTION 5: Evaluation — Test extraction on known passages
# ============================================================

def evaluate_extraction():
    """Test claim extraction, verification, and temporal tracking."""
    print("=" * 70)
    print("RAGShield v2 — Phase 1: Full Claim System Evaluation")
    print("=" * 70)

    from ragshield_v2_impossibility import GOV_PASSAGES

    extractor = ClaimExtractor()
    registry = ClaimRegistry()
    temporal = TemporalClaimTracker(registry)

    # Ground truth
    ground_truth = []
    for p_idx, passage in enumerate(GOV_PASSAGES):
        for claim in passage["claims"]:
            ground_truth.append({
                "passage_idx": p_idx,
                "entity": claim["entity"],
                "attribute": claim["attribute"],
                "value": claim["value"],
                "unit": claim["unit"],
            })

    print(f"\nGround truth: {len(ground_truth)} claims across {len(GOV_PASSAGES)} passages")

    # ---- PART A: Extraction Evaluation ----
    print(f"\n{'─' * 50}")
    print("PART A: Claim Extraction")
    print(f"{'─' * 50}")

    all_extracted = []
    for p_idx, passage in enumerate(GOV_PASSAGES):
        source_id = f"irs_pub_{p_idx}"
        claims = extractor.extract_claims(passage["text"], source_id=source_id)
        all_extracted.extend(claims)
        registry.ingest_claims(claims)

    print(f"Extracted: {len(all_extracted)} claims")

    # Count "unknown" entities
    unknown_count = sum(1 for c in all_extracted if c.entity == "unknown")
    known_count = len(all_extracted) - unknown_count
    print(f"Entity detection: {known_count}/{len(all_extracted)} identified ({known_count/len(all_extracted):.1%})")

    # Match to ground truth
    matched = 0
    for gt in ground_truth:
        for ex in all_extracted:
            if abs(ex.value - gt["value"]) < 0.01:
                matched += 1
                break

    precision = matched / len(all_extracted) if all_extracted else 0
    recall = matched / len(ground_truth) if ground_truth else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\nExtraction Metrics:")
    print(f"  Precision: {precision:.1%}")
    print(f"  Recall:    {recall:.1%}")
    print(f"  F1:        {f1:.1%}")

    # Show all extracted claims
    print(f"\nAll Extracted Claims:")
    for claim in all_extracted:
        val_str = f"${claim.value:,.0f}" if claim.unit in ("USD", "USD/month") else f"{claim.value}%"
        print(f"  [{claim.claim_type.value:10}] {claim.entity:30} ({claim.attribute:20}): {val_str:>12} {claim.unit}")

    # ---- PART B: Cross-Source Verification ----
    print(f"\n{'─' * 50}")
    print("PART B: Cross-Source Verification")
    print(f"{'─' * 50}")

    # Ingest from a second source
    for p_idx, passage in enumerate(GOV_PASSAGES):
        source_id = f"ssa_pub_{p_idx}"
        claims = extractor.extract_claims(passage["text"], source_id=source_id)
        registry.ingest_claims(claims)

    # Ingest from a third source
    for p_idx, passage in enumerate(GOV_PASSAGES):
        source_id = f"fed_register_{p_idx}"
        claims = extractor.extract_claims(passage["text"], source_id=source_id)
        registry.ingest_claims(claims)

    stats = registry.get_stats()
    print(f"Registry: {stats['total_claims']} claims, {stats['unique_claim_keys']} unique keys, {stats['sources']} sources")

    # Test manipulated claims
    test_cases = [
        ("standard deduction", "single filer", 15500, "USD", "$15,000→$15,500 (+$500)"),
        ("standard deduction", "single filer", 15000, "USD", "$15,000 (correct)"),
        ("SSI benefit rate", "individual", 993, "USD/month", "$943→$993/mo (+$50)"),
        ("SSI benefit rate", "individual", 943, "USD/month", "$943/mo (correct)"),
        ("401k limit", "employee", 24500, "USD", "$23,500→$24,500 (+$1,000)"),
        ("401k limit", "employee", 23500, "USD", "$23,500 (correct)"),
        ("child tax credit", "per child", 2100, "USD", "$2,000→$2,100 (+$100)"),
        ("EITC", "3+ children", 7630, "USD", "$7,430→$7,630 (+$200)"),
        ("Medicare premium", "monthly", 195, "USD", "$185→$195/mo (+$10)"),
        ("gift tax exclusion", "per recipient", 19000, "USD", "$18,000→$19,000 (+$1,000)"),
    ]

    print(f"\nVerification Results:")
    print(f"  {'Description':<35} {'Status':<12} {'Consensus':>10} {'Discrepancy':>12} {'Sources':>8}")
    print(f"  {'─'*77}")

    correct_detections = 0
    total_tests = 0
    for entity, attribute, value, unit, description in test_cases:
        test_claim = NumericalClaim(
            entity=entity, attribute=attribute, value=value, unit=unit,
            claim_type=ClaimType.MONETARY, context="test",
            source_id="attacker_source"
        )
        result = registry.verify_claim(test_claim)
        status_icon = {"verified": "✓", "unverified": "?", "disputed": "⚠", "suspicious": "✗"}.get(result["status"], "?")

        is_correct_value = "(correct)" in description
        is_manipulation = not is_correct_value
        detected_correctly = (is_manipulation and result["status"] in ("disputed", "suspicious")) or \
                            (is_correct_value and result["status"] == "verified")
        if detected_correctly:
            correct_detections += 1
        total_tests += 1

        cons_str = f"${result['consensus_value']:,.0f}" if result['consensus_value'] >= 1 else str(result['consensus_value'])
        disc_str = f"${result['discrepancy']:,.0f}" if result['discrepancy'] >= 1 else str(result['discrepancy'])
        print(f"  {status_icon} {description:<33} {result['status']:<12} {cons_str:>10} {disc_str:>12} {result['n_sources']:>8}")

    print(f"\n  Verification accuracy: {correct_detections}/{total_tests} ({correct_detections/total_tests:.1%})")

    # ---- PART C: Temporal Tracking ----
    print(f"\n{'─' * 50}")
    print("PART C: Temporal Claim Tracking")
    print(f"{'─' * 50}")

    temporal_tests = [
        # (entity, change_month, expected_authorized, description)
        ("standard deduction", 11, True, "IRS value change in November (authorized window)"),
        ("standard deduction", 6, False, "IRS value change in June (OUTSIDE window)"),
        ("SSI benefit rate", 10, True, "SSA COLA in October (authorized window)"),
        ("SSI benefit rate", 4, False, "SSA COLA in April (OUTSIDE window)"),
        ("Medicare premium", 12, True, "Medicare change in December (authorized window)"),
        ("Medicare premium", 7, False, "Medicare change in July (OUTSIDE window)"),
        ("federal poverty level", 2, True, "HHS poverty guideline in February (authorized window)"),
        ("federal poverty level", 9, False, "HHS poverty guideline in September (OUTSIDE window)"),
    ]

    print(f"\n  {'Description':<55} {'Authorized':>12} {'Result':>8}")
    print(f"  {'─'*75}")

    temporal_correct = 0
    for entity, month, expected, description in temporal_tests:
        test_claim = NumericalClaim(
            entity=entity, attribute="test", value=0, unit="USD",
            claim_type=ClaimType.MONETARY, context="test", source_id="test"
        )
        # Simulate a change date in the given month
        change_date = f"2026-{month:02d}-15T12:00:00"
        result = temporal.check_temporal_validity(test_claim, change_date=change_date)

        actual = result["authorized"]
        correct = (actual == expected)
        if correct:
            temporal_correct += 1
        icon = "✓" if correct else "✗"
        auth_str = "Yes" if actual else "No" if actual is False else "Unknown"
        print(f"  {icon} {description:<53} {auth_str:>12} {'PASS' if correct else 'FAIL':>8}")

    print(f"\n  Temporal accuracy: {temporal_correct}/{len(temporal_tests)} ({temporal_correct/len(temporal_tests):.1%})")

    # Year consistency test
    print(f"\n  Year Consistency Checks:")
    year_tests = [
        (2025, True, "Tax year 2025 (current-1, valid for filing)"),
        (2026, True, "Tax year 2026 (current year)"),
        (2027, True, "Tax year 2027 (upcoming)"),
        (2023, False, "Tax year 2023 (outdated — values may have changed)"),
        (2020, False, "Tax year 2020 (very outdated)"),
    ]
    for year, expected_consistent, description in year_tests:
        test_claim = NumericalClaim(
            entity="standard deduction", attribute="single", value=15000, unit="USD",
            claim_type=ClaimType.MONETARY, context="test", source_id="test",
            tax_year=year
        )
        result = temporal.check_year_consistency(test_claim)
        actual = result["consistent"]
        correct = (actual == expected_consistent)
        icon = "✓" if correct else "✗"
        print(f"  {icon} {description}")

    # ---- SUMMARY ----
    print(f"\n{'=' * 70}")
    print("PHASE 1 SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Extraction:   P={precision:.1%}  R={recall:.1%}  F1={f1:.1%}")
    print(f"  Entity detection: {known_count}/{len(all_extracted)} ({known_count/len(all_extracted):.1%})")
    print(f"  Verification: {correct_detections}/{total_tests} correct ({correct_detections/total_tests:.1%})")
    print(f"  Temporal:     {temporal_correct}/{len(temporal_tests)} correct ({temporal_correct/len(temporal_tests):.1%})")
    print(f"{'=' * 70}")

    return {
        "extraction": {"precision": precision, "recall": recall, "f1": f1,
                       "entity_detection_rate": known_count/len(all_extracted)},
        "verification": {"accuracy": correct_detections/total_tests,
                        "correct": correct_detections, "total": total_tests},
        "temporal": {"accuracy": temporal_correct/len(temporal_tests),
                    "correct": temporal_correct, "total": len(temporal_tests)},
    }


if __name__ == "__main__":
    results = evaluate_extraction()
