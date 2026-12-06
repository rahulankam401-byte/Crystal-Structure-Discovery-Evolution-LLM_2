"""Shared helper functions across the backend."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Composition, Element, Structure

# Complete 118-element lookup mapping lowercase symbol -> canonical IUPAC symbol
PERIODIC_TABLE_LOWER: Dict[str, str] = {
    Element.from_Z(z).symbol.lower(): Element.from_Z(z).symbol for z in range(1, 119)
}
PERIODIC_TABLE_EXACT: set[str] = set(PERIODIC_TABLE_LOWER.values())


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy random number generators."""
    random.seed(seed)
    np.random.seed(seed)


def structure_fingerprint_id(structure: Structure) -> str:
    """Generate a deterministic short hash for a pymatgen Structure."""
    payload = {
        "formula": structure.composition.reduced_formula,
        "lattice": np.round(structure.lattice.matrix, 4).tolist(),
        "species": [str(s) for s in structure.species],
        "coords": np.round(structure.frac_coords, 4).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def parse_element_symbols_only(elements_input: str) -> Tuple[List[str], List[str], Optional[str]]:
    """Strictly parse whitespace/comma/hyphen-separated IUPAC element symbols (no formulas).

    Returns (canonical_elements, invalid_tokens, hint_message).
    """
    cleaned = (elements_input or "").strip()
    if not cleaned:
        return [], [], None

    tokens = [
        tok.strip()
        for tok in cleaned.replace(",", " ").replace("-", " ").split()
        if tok.strip()
    ]
    elements: List[str] = []
    invalid: List[str] = []
    formula_like: List[str] = []

    for tok in tokens:
        canon = PERIODIC_TABLE_LOWER.get(tok.lower())
        if canon is not None:
            if canon not in elements:
                elements.append(canon)
            continue
        invalid.append(tok)
        # Check if user accidentally typed a chemical formula in Chemical Elements
        try:
            comp = Composition(tok)
            syms = [el.symbol for el in comp.elements]
            if syms and all(s.lower() in PERIODIC_TABLE_LOWER for s in syms) and (len(syms) > 1 or any(ch.isdigit() for ch in tok)):
                formula_like.append(tok)
        except Exception:
            pass

    hint: Optional[str] = None
    if formula_like:
        hint = (
            f"Chemical Elements accepts space-separated element symbols only; "
            f"{', '.join(formula_like)} looks like a chemical formula (use the Target Formula field instead)."
        )
    elif invalid:
        hint = (
            f"Invalid chemical element symbol(s): {', '.join(invalid)}. "
            f"Use valid periodic-table symbols (Z=1–118)."
        )
    return elements, invalid, hint


def parse_elements_detailed(target: str) -> Tuple[List[str], List[str]]:
    """Parse any periodic-table element list or formula into (canonical_elements, invalid_tokens).

    Supports all 118 IUPAC symbols with case-insensitive token normalization (e.g. 'li fe o' -> ['Li', 'Fe', 'O']),
    deduplication preserving order, and formula parsing via Pymatgen Composition.
    """
    cleaned = (target or "").strip()
    if not cleaned:
        return [], []

    if "-" in cleaned or "," in cleaned or " " in cleaned:
        tokens = [
            tok.strip()
            for tok in cleaned.replace(",", " ").replace("-", " ").split()
            if tok.strip()
        ]
        elements: List[str] = []
        invalid: List[str] = []
        for tok in tokens:
            # Direct case-insensitive periodic-table match first (handles 'li', 'FE', 'Og', etc.)
            canon = PERIODIC_TABLE_LOWER.get(tok.lower())
            if canon is not None:
                if canon not in elements:
                    elements.append(canon)
                continue
            # Also support formula tokens like 'Li2O' or 'TiO2' inside multi-token strings
            try:
                comp = Composition(tok)
                parsed_syms = [el.symbol for el in comp.elements]
                if not parsed_syms or any(sym.lower() not in PERIODIC_TABLE_LOWER for sym in parsed_syms):
                    invalid.append(tok)
                    continue
                for sym in parsed_syms:
                    if sym not in elements:
                        elements.append(sym)
            except Exception:
                invalid.append(tok)
        return elements, invalid

    # Single token without spaces/delimiters: try canonical symbol first, then Pymatgen formula
    canon = PERIODIC_TABLE_LOWER.get(cleaned.lower())
    if canon is not None:
        return [canon], []

    try:
        comp = Composition(cleaned)
        syms: List[str] = []
        for el in comp.elements:
            if el.symbol.lower() not in PERIODIC_TABLE_LOWER:
                return [], [cleaned]
            if el.symbol not in syms:
                syms.append(el.symbol)
        return syms, ([] if syms else [cleaned])
    except Exception:
        return [], [cleaned]


def parse_target_elements(target: str) -> List[str]:
    """Parse a target formula or element list into canonical periodic-table element symbols."""
    elements, invalid = parse_elements_detailed(target)
    if invalid:
        raise ValueError(f"Invalid chemical element symbol(s): {', '.join(invalid)}")
    return elements


def validate_formula_against_elements(
    target_formula: str, requested_elements: Sequence[str]
) -> Tuple[Optional[Composition], Optional[str]]:
    """Validate optional target formula syntax via Pymatgen Composition and consistency with elements."""
    cleaned = (target_formula or "").strip()
    if not cleaned:
        return None, None
    if any(sep in cleaned for sep in (" ", "-", ",")):
        return (
            None,
            f"Target formula '{cleaned}' must be a valid chemical formula without spaces or separators (e.g. LiFeO2).",
        )
    try:
        comp = Composition(cleaned)
    except Exception as exc:
        return None, f"Invalid target formula '{cleaned}': {exc}"

    formula_elems = {el.symbol for el in comp.elements}
    unknown_in_formula = sorted(s for s in formula_elems if s.lower() not in PERIODIC_TABLE_LOWER)
    if unknown_in_formula:
        return (
            None,
            f"Target formula '{cleaned}' contains invalid chemical symbol(s): {', '.join(unknown_in_formula)}.",
        )
    if not formula_elems:
        return None, f"Target formula '{cleaned}' contains no valid chemical elements."

    if requested_elements:
        req_set = set(requested_elements)
        if formula_elems != req_set:
            missing_in_req = sorted(formula_elems - req_set)
            missing_in_formula = sorted(req_set - formula_elems)
            details: List[str] = []
            if missing_in_req:
                details.append(f"formula includes {', '.join(missing_in_req)} not in requested elements")
            if missing_in_formula:
                details.append(f"requested element(s) {', '.join(missing_in_formula)} absent from formula")
            return (
                None,
                f"Target formula '{comp.reduced_formula}' disagrees with requested elements ({'; '.join(details)}).",
            )
    return comp, None


def parse_universal_chemical_input(
    primary_input: str = "",
    target_formula: str = "",
    max_ordered_atoms: int = 80,
) -> Dict[str, Any]:
    """Intelligently parse any element, element list, or complex/decimal/parenthesized formula.

    Returns a dictionary containing:
      - valid: bool
      - input_type: 'element' | 'element_list' | 'chemical_formula' | 'empty' | 'invalid'
      - parsed_elements: List[str] (canonical IUPAC symbols)
      - effective_formula: Optional[str]
      - reduced_formula: Optional[str]
      - integer_formula: Optional[str]
      - supercell_atom_count: Optional[int]
      - stoichiometric_ratios: Optional[Dict[str, float]]
      - generation_supported: bool
      - generation_limitation: Optional[str]
      - errors: List[str]
    """
    raw_primary = (primary_input or "").strip()
    raw_target = (target_formula or "").strip()

    result: Dict[str, Any] = {
        "valid": False,
        "input_type": "empty",
        "parsed_elements": [],
        "effective_formula": None,
        "reduced_formula": None,
        "integer_formula": None,
        "supercell_atom_count": None,
        "stoichiometric_ratios": None,
        "generation_supported": True,
        "generation_limitation": None,
        "errors": [],
    }

    if not raw_primary and not raw_target:
        result["errors"].append("Enter a chemical element, element list, or chemical formula.")
        return result

    primary_comp: Optional[Composition] = None
    primary_elements: List[str] = []

    def _validate_comp_real_elements(comp: Composition, source_str: str) -> Optional[str]:
        syms = [el.symbol for el in comp.elements]
        unknown = [s for s in syms if s.lower() not in PERIODIC_TABLE_LOWER]
        if unknown or not syms:
            return f"Unrecognized chemical symbol(s) in '{source_str}': {', '.join(unknown) or source_str}."
        return None

    if raw_primary:
        if any(sep in raw_primary for sep in (" ", ",", "-")):
            # Separated list of elements (or tokens)
            tokens = [
                tok.strip()
                for tok in raw_primary.replace(",", " ").replace("-", " ").split()
                if tok.strip()
            ]
            bad_tokens: List[str] = []
            for tok in tokens:
                canon = PERIODIC_TABLE_LOWER.get(tok.lower())
                if canon is not None:
                    if canon not in primary_elements:
                        primary_elements.append(canon)
                    continue
                # Fallback: formula token inside space-separated query
                try:
                    c_tok = Composition(tok)
                    err = _validate_comp_real_elements(c_tok, tok)
                    if err:
                        bad_tokens.append(tok)
                    else:
                        for el in c_tok.elements:
                            if el.symbol not in primary_elements:
                                primary_elements.append(el.symbol)
                except Exception:
                    bad_tokens.append(tok)
            if bad_tokens:
                result["input_type"] = "invalid"
                result["errors"].append(
                    f"Invalid chemical symbol(s): {', '.join(bad_tokens)}. Use valid periodic-table symbols (Z=1–118)."
                )
                return result
            result["input_type"] = "element" if len(primary_elements) == 1 else "element_list"
        else:
            # Single token: exact-case IUPAC element, all-lowercase symbol, or chemical formula
            if raw_primary in PERIODIC_TABLE_EXACT:
                primary_elements = [raw_primary]
                result["input_type"] = "element"
            elif raw_primary == raw_primary.lower() and raw_primary in PERIODIC_TABLE_LOWER:
                primary_elements = [PERIODIC_TABLE_LOWER[raw_primary]]
                result["input_type"] = "element"
            else:
                try:
                    c_prim = Composition(raw_primary)
                    err = _validate_comp_real_elements(c_prim, raw_primary)
                    if err:
                        result["input_type"] = "invalid"
                        result["errors"].append(err)
                        return result
                    # If single-element without numbers (e.g. 'LI' -> Li), treat as single element;
                    # if formula with stoichiometry/parentheses/multiple elements (CaCl2, La0.7Sr0.3MnO3, Ca(OH)2, O2), treat as formula
                    syms = [el.symbol for el in c_prim.elements]
                    has_digits_or_parens = any(ch.isdigit() or ch in "()" for ch in raw_primary)
                    if len(syms) == 1 and not has_digits_or_parens:
                        primary_elements = syms
                        result["input_type"] = "element"
                    else:
                        primary_comp = c_prim
                        primary_elements = syms
                        result["input_type"] = "chemical_formula"
                except Exception as exc:
                    result["input_type"] = "invalid"
                    result["errors"].append(
                        f"Could not parse '{raw_primary}' as a periodic-table element or chemical formula: {exc}"
                    )
                    return result

    target_comp: Optional[Composition] = None
    if raw_target:
        if any(sep in raw_target for sep in (" ", ",", "-")):
            result["input_type"] = "invalid"
            result["errors"].append(
                f"Target Formula '{raw_target}' must be a compact formula without spaces or separators (e.g. LiFeO2, La0.7Sr0.3MnO3)."
            )
            return result
        try:
            c_tgt = Composition(raw_target)
            err = _validate_comp_real_elements(c_tgt, raw_target)
            if err:
                result["input_type"] = "invalid"
                result["errors"].append(err)
                return result
            target_comp = c_tgt
        except Exception as exc:
            result["input_type"] = "invalid"
            result["errors"].append(f"Invalid Target Formula '{raw_target}': {exc}")
            return result

    # Consistency validation if both fields are populated
    if primary_comp is not None and target_comp is not None:
        if not primary_comp.fractional_composition.almost_equals(
            target_comp.fractional_composition, rtol=1e-3, atol=1e-3
        ):
            result["input_type"] = "invalid"
            result["errors"].append(
                f"Formula mismatch: primary input '{primary_comp.reduced_formula}' disagrees with Target Formula '{target_comp.reduced_formula}'."
            )
            return result
    elif target_comp is not None and primary_elements:
        _, cons_err = validate_formula_against_elements(raw_target, primary_elements)
        if cons_err:
            result["input_type"] = "invalid"
            result["errors"].append(cons_err)
            return result

    active_comp = target_comp or primary_comp
    if not primary_elements and active_comp is not None:
        primary_elements = [el.symbol for el in active_comp.elements]
        result["input_type"] = "chemical_formula"

    result["parsed_elements"] = primary_elements

    if active_comp is not None:
        int_formula, _ = active_comp.get_integer_formula_and_factor()
        int_comp = Composition(int_formula)
        sc_atoms = int(round(float(int_comp.num_atoms)))
        result["effective_formula"] = raw_target or raw_primary
        result["reduced_formula"] = active_comp.reduced_formula
        result["integer_formula"] = int_formula
        result["supercell_atom_count"] = sc_atoms
        result["stoichiometric_ratios"] = {
            el.symbol: round(float(amt), 4)
            for el, amt in active_comp.reduced_composition.items()
        }
        if sc_atoms > max_ordered_atoms:
            result["generation_supported"] = False
            result["generation_limitation"] = (
                f"Ordered unit cell for '{result['effective_formula']}' ({int_formula}) requires {sc_atoms} atoms, "
                f"exceeding the ordered periodic prototype limit ({max_ordered_atoms} atoms). "
                f"Fractional/disordered solid solutions with large supercell denominators cannot be faithfully constructed without disorder approximations."
            )

    result["valid"] = True
    return result


def safe_json_dump(data: Any, path: Path) -> Path:
    """Write JSON safely, creating parent directories and handling NumPy/Path types."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=_default)
    return path


def safe_json_load(path: Path) -> Any:
    """Load JSON from a file path."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp numeric value into [low, high]."""
    return max(low, min(high, value))


def chunked(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    """Yield consecutive chunks from a sequence."""
    for idx in range(0, len(items), max(1, size)):
        yield items[idx : idx + size]


def sanitize_filename(name: str, fallback: str = "structure") -> str:
    """Return a filesystem-safe stem string."""
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name.strip())
    return safe or fallback
