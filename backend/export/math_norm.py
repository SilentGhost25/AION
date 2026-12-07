"""End-to-end Mathematical & Unicode Normalization for Storage, DOCX, and PDF."""

from __future__ import annotations

import html
import re
from typing import Dict

_LATEX_SYMBOLS: Dict[str, str] = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ",
    r"\epsilon": "ε", r"\varepsilon": "ε", r"\zeta": "ζ", r"\eta": "η",
    r"\theta": "θ", r"\iota": "ι", r"\kappa": "κ", r"\lambda": "λ",
    r"\mu": "μ", r"\nu": "ν", r"\xi": "ξ", r"\pi": "π",
    r"\rho": "ρ", r"\sigma": "σ", r"\tau": "τ", r"\upsilon": "υ",
    r"\phi": "φ", r"\varphi": "φ", r"\chi": "χ", r"\psi": "ψ",
    r"\omega": "ω",
    r"\Gamma": "Γ", r"\Delta": "Δ", r"\Theta": "Θ", r"\Lambda": "Λ",
    r"\Xi": "Ξ", r"\Pi": "Π", r"\Sigma": "Σ", r"\Phi": "Φ",
    r"\Psi": "Ψ", r"\Omega": "Ω",
    r"\times": "×", r"\cdot": "·", r"\div": "÷", r"\pm": "±", r"\mp": "∓",
    r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥",
    r"\neq": "≠", r"\ne": "≠", r"\approx": "≈", r"\equiv": "≡",
    r"\propto": "∝", r"\infty": "∞", r"\partial": "∂", r"\nabla": "∇",
    r"\sum": "∑", r"\prod": "∏", r"\int": "∫", r"\sqrt": "√",
    r"\degree": "°", r"\circ": "°", r"\rightarrow": "→", r"\to": "→",
    r"\leftarrow": "←", r"\Rightarrow": "⇒", r"\in": "∈",
}

_SORTED_SYMBOLS = sorted(_LATEX_SYMBOLS.items(), key=lambda kv: len(kv[0]), reverse=True)

_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
_FRAC_RE = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")


def _heal_control_chars(text: str) -> str:
    """Repair JSON control-char accidents like \\t + imes -> \\times."""
    t = text
    t = t.replace("\times", "\\times").replace("\theta", "\\theta").replace("\tau", "\\tau")
    t = t.replace("\frac", "\\frac").replace("\beta", "\\beta").replace("\nabla", "\\nabla")
    return t


def normalize_math_text(raw: str) -> str:
    """
    Normalize literal Unicode escapes (e.g. A\\u2032 -> A′) and control-char
    artifacts while preserving valid mathematical notation.
    """
    if not raw:
        return ""
    t = _heal_control_chars(str(raw))
    # Decode literal \uXXXX escapes without double-decoding already valid Unicode
    t = _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), t)
    # Collapse accidental double backslashes before known LaTeX tokens (e.g. \\mu -> \mu)
    for sym, _ in _SORTED_SYMBOLS:
        t = t.replace("\\" + sym, sym)
    t = t.replace("\\\\frac", "\\frac")
    return t


def _replace_latex_tokens(text: str) -> str:
    t = normalize_math_text(text)
    # Strip inline $...$ or \(...\) math delimiters
    t = re.sub(r"\$([^$]+)\$", r"\1", t)
    t = t.replace(r"\(", "").replace(r"\)", "")
    # Expand \frac{a}{b} -> (a)/(b)
    for _ in range(3):
        t = _FRAC_RE.sub(r"(\1)/(\2)", t)
    # Replace LaTeX symbol commands using boundary check so \mu doesn't break \multiple
    for cmd, uni in _SORTED_SYMBOLS:
        pat = re.compile(re.escape(cmd) + r"(?![A-Za-z])")
        t = pat.sub(uni, t)
    t = t.replace("^{\\circ}", "°").replace("^\\circ", "°")
    return t


def render_math_for_reportlab(text: str) -> str:
    """Convert normalized math notation into ReportLab XML (<super>/<sub> + Unicode)."""
    t = _replace_latex_tokens(text)
    escaped = html.escape(t, quote=False)
    # Convert Unicode superscript signs missing from ArialUni (⁻, ⁺) to ReportLab <super>
    escaped = escaped.replace("\u207b", "<super>-</super>").replace("\u207a", "<super>+</super>")
    # ^{...} and ^x -> <super>...</super>
    escaped = re.sub(r"\^\{([^{}]+)\}", r"<super>\1</super>", escaped)
    escaped = re.sub(r"\^([A-Za-z0-9+\-′]+)", r"<super>\1</super>", escaped)
    # _{...} and _x -> <sub>...</sub> (avoid touching words like module_1)
    escaped = re.sub(r"(?<=[A-Za-z0-9α-ωΑ-Ω])_\{([^{}]+)\}", r"<sub>\1</sub>", escaped)
    escaped = re.sub(r"(?<=[A-Za-z0-9α-ωΑ-Ω])_([A-Za-z0-9]{1,3})(?![A-Za-z0-9_])", r"<sub>\1</sub>", escaped)
    return escaped


_DOCX_SCRIPT_RE = re.compile(
    r"(\^\{[^{}]+\}|\^[A-Za-z0-9+\-′]+|(?<=[A-Za-z0-9α-ωΑ-Ω])_\{[^{}]+\}|(?<=[A-Za-z0-9α-ωΑ-Ω])_[A-Za-z0-9]{1,3}(?![A-Za-z0-9_]))"
)


def add_math_runs_to_docx_paragraph(paragraph, text: str) -> None:
    """Render normalized math text into python-docx runs with true superscript/subscript."""
    t = _replace_latex_tokens(text)
    pos = 0
    for m in _DOCX_SCRIPT_RE.finditer(t):
        if m.start() > pos:
            paragraph.add_run(t[pos:m.start()])
        tok = m.group(0)
        run = paragraph.add_run(tok[2:-1] if tok[1] == "{" else tok[1:])
        if tok.startswith("^"):
            run.font.superscript = True
        else:
            run.font.subscript = True
        pos = m.end()
    if pos < len(t):
        paragraph.add_run(t[pos:])
