"""Canonical 24-class antimicrobial dictionary and route rules (Section S1.5).

Directly mirrors Additional file 1 (Section S1.5 & Table S1C) so code and
manuscript methodology stay 100% synchronized.
"""
from __future__ import annotations

import re
import pandas as pd

# Exact 24 pharmacological classes enumerated in Section S1.5
ANTIMICROBIAL_CLASSES: dict[int, tuple[str, tuple[str, ...]]] = {
    1: (
        "Natural & Aminopenicillins",
        (
            r"ampicillin",
            r"amoxicillin",
            r"penicillin(?:\s+(?:g|v|vk|potassium|sodium|benzathine|procaine))?",
        ),
    ),
    2: (
        "Antipseudomonal & Extended-Spectrum Penicillins",
        (r"piperacillin", r"ticarcillin", r"mezlocillin"),
    ),
    3: (
        "Penicillinase-Resistant Penicillins",
        (r"nafcillin", r"oxacillin", r"dicloxacillin"),
    ),
    4: (
        "Beta-Lactamase Inhibitor Combinations",
        (
            r"piperacillin[-/\s]+tazobactam",
            r"ampicillin[-/\s]+sulbactam",
            r"amoxicillin[-/\s]+clavulan(?:ate|ic(?:\s+acid)?)",
        ),
    ),
    5: (
        "First-Generation Cephalosporins",
        (r"cefazolin", r"cephalexin", r"cefadroxil"),
    ),
    6: (
        "Second-Generation Cephalosporins",
        (r"cefuroxime", r"cefoxitin", r"cefotetan", r"cefaclor", r"cefprozil"),
    ),
    7: (
        "Third-Generation Cephalosporins",
        (r"ceftriaxone", r"ceftazidime", r"cefotaxime", r"cefpodoxime", r"cefdinir"),
    ),
    8: ("Fourth-Generation Cephalosporins", (r"cefepime",)),
    9: (
        "Fifth-Generation / Advanced Cephalosporins",
        (r"ceftaroline(?:\s+fosamil)?",),
    ),
    10: (
        "Carbapenems",
        (r"meropenem", r"imipenem(?:[-/\s]+cilastatin)?", r"ertapenem", r"doripenem"),
    ),
    11: ("Monobactams", (r"aztreonam",)),
    12: (
        "Fluoroquinolones",
        (r"ciprofloxacin", r"levofloxacin", r"moxifloxacin"),
    ),
    13: (
        "Aminoglycosides",
        (r"gentamicin", r"tobramycin", r"amikacin", r"streptomycin"),
    ),
    14: ("Glycopeptides", (r"vancomycin",)),
    15: ("Lipopeptides & Lipoglycopeptides", (r"daptomycin",)),
    16: ("Oxazolidinones", (r"linezolid",)),
    17: (
        "Macrolides & Ketolides",
        (r"azithromycin", r"clarithromycin", r"erythromycin"),
    ),
    18: (
        "Tetracyclines & Glycylcyclines",
        (r"doxycycline", r"minocycline", r"tigecycline"),
    ),
    19: (
        "Sulfonamides & Trimethoprim",
        (
            r"sulfameth(?:oxazole)?[-/\s]+trimethoprim",
            r"trimethoprim[-/\s]+sulfameth(?:oxazole)?",
            r"sulfamethoxazole",
            r"trimethoprim",
            r"co-?trimoxazole",
        ),
    ),
    20: ("Nitroimidazoles", (r"metronidazole",)),
    21: ("Lincosamides", (r"clindamycin",)),
    22: (
        "Polymyxins",
        (r"colistimethate(?:\s+sodium)?", r"colistin", r"polymyxin\s*b"),
    ),
    23: ("Rifamycins", (r"rifampin", r"rifampicin")),
    24: (
        "Other Systemic Antibacterials, Antifungals, & Antivirals",
        (
            r"nitrofurantoin",
            r"fosfomycin",
            r"fluconazole",
            r"voriconazole",
            r"posaconazole",
            r"amphotericin(?:\s+b)?",
            r"micafungin",
            r"caspofungin",
            r"anidulafungin",
            r"acyclovir",
            r"ganciclovir",
        ),
    ),
}

ALL_ANTIMICROBIAL_PATTERNS: tuple[str, ...] = tuple(
    pattern
    for _, (_, patterns) in sorted(ANTIMICROBIAL_CLASSES.items())
    for pattern in patterns
)

# Boundary-aware regex matching whole agent tokens inside formulary strings (e.g., "*Vancomycin HCl*")
ANTIMICROBIAL_REGEX = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(ALL_ANTIMICROBIAL_PATTERNS) + r")(?![A-Za-z])",
    flags=re.IGNORECASE,
)

# Section S1.5 / Table S1C routes
IV_ROUTES: frozenset[str] = frozenset(
    {"IV", "IVPB", "IV BOLUS", "IV DRIP", "IV INFUSION", "INTRAVENOUS"}
)
ENTERAL_ROUTES: frozenset[str] = frozenset(
    {"PO", "PO/NG", "NG", "GT", "OGT", "ORAL", "NASOGASTRIC", "GASTROSTOMY TUBE"}
)
SYSTEMIC_ROUTES: frozenset[str] = IV_ROUTES | ENTERAL_ROUTES

EXCLUDED_ROUTE_REGEX = re.compile(
    r"\b(?:TOP|TOPICAL|OPHTH|OPHTHALMIC|OU|OS|OD|EYE|OTIC|EAR|AU|AS|AD|"
    r"IH|INH|INHALATION|NEB|NEBULIZED|IRRIG|IRRIGATION|FLUSH|LOCK)\b",
    flags=re.IGNORECASE,
)

EXCLUDED_PRODUCT_REGEX = re.compile(
    r"\b(?:CREAM|OINTMENT|OPHTH(?:ALMIC)?|OTIC|EYE\s*DROP|EAR\s*DROP|"
    r"CATHETER\s*FLUSH|ANTIBIOTIC\s*LOCK|LOCK\s*SOLUTION|BLADDER|"
    r"IRRIG(?:ATION)?|INHAL(?:ATION|ER)?|NEBULIZ(?:ED|ER)?|SHAMPOO|"
    r"TOPICAL|LOTION|SWAB|GEL)\b",
    flags=re.IGNORECASE,
)


def mask_qualifying_antimicrobial_names(series: pd.Series) -> pd.Series:
    """Return boolean mask for drug/medication strings matching the 24-class list and not topical/flush/inhaled."""
    s = series.fillna("").astype(str)
    is_abx = s.str.contains(ANTIMICROBIAL_REGEX, regex=True, na=False)
    is_excluded_form = s.str.contains(EXCLUDED_PRODUCT_REGEX, regex=True, na=False)
    return is_abx & ~is_excluded_form


def filter_systemic_route_mask(route_series: pd.Series, routes_mode: str = "systemic", allow_missing: bool = False) -> pd.Series:
    """Return boolean mask enforcing Section S1.5 routes and excluding topical/ophthalmic/otic/inhaled."""
    allowed = SYSTEMIC_ROUTES if routes_mode == "systemic" else IV_ROUTES
    r_clean = route_series.fillna("").astype(str).str.upper().str.strip()
    is_allowed = r_clean.isin(allowed)
    is_explicit_excluded = r_clean.str.contains(EXCLUDED_ROUTE_REGEX, regex=True, na=False)
    if allow_missing:
        return (is_allowed | (r_clean == "")) & ~is_explicit_excluded
    return is_allowed & ~is_explicit_excluded
