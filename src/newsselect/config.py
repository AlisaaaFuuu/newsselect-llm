"""Central configuration: paths, universe, splits and experiment constants.

Everything that changes an experimental result lives here or in
``experiments/config.yaml`` so runs are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

LLM_PATH = MODELS / "Qwen3-0.6B-Q4_K_M.gguf"
LLM_SHA256 = "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a"
EMBED_DIR = MODELS / "all-MiniLM-L6-v2"

MARKET_TZ = "America/New_York"

# Company aliases used to validate a ticker tag against the article text.
# The source dataset tags tickers automatically and produces false positives
# (single-letter tickers such as T/C/V, and site boilerplate).  An article is
# kept for a ticker only if one alias (case-sensitive word match) or the
# "(TICKER)" / "NASDAQ:TICKER" pattern appears in its title or lead.
ALIASES: dict[str, list[str]] = {
    "AAPL": ["Apple", "iPhone", "Tim Cook"],
    "MSFT": ["Microsoft", "Satya Nadella", "Azure"],
    "AMZN": ["Amazon", "AWS", "Andy Jassy", "Jeff Bezos"],
    "GOOGL": ["Google", "Alphabet", "YouTube", "Sundar Pichai"],
    "META": ["Meta Platforms", "Facebook", "Instagram", "WhatsApp", "Zuckerberg", "Meta"],
    "TSLA": ["Tesla", "Elon Musk"],
    "NVDA": ["Nvidia", "NVIDIA", "Jensen Huang"],
    "V": ["Visa"],
    "MA": ["Mastercard"],
    "JPM": ["JPMorgan", "JP Morgan", "J.P. Morgan", "Jamie Dimon", "Chase"],
    "GS": ["Goldman Sachs", "Goldman"],
    "BAC": ["Bank of America", "BofA"],
    "WFC": ["Wells Fargo"],
    "C": ["Citigroup", "Citi", "Citibank"],
    "T": ["AT&T"],
    "VZ": ["Verizon"],
    "BA": ["Boeing"],
    "INTC": ["Intel"],
    "MU": ["Micron"],
    "NFLX": ["Netflix"],
    "DIS": ["Disney"],
    "GE": ["General Electric", "GE Aerospace", "GE HealthCare", "GE Vernova"],
    "WMT": ["Walmart"],
    "ORCL": ["Oracle"],
    "KO": ["Coca-Cola", "Coca Cola", "Coke"],
    "PYPL": ["PayPal", "Venmo"],
    "MRNA": ["Moderna"],
    "CVX": ["Chevron"],
    "PFE": ["Pfizer"],
    "CRM": ["Salesforce"],
    "COST": ["Costco"],
    "JNJ": ["Johnson & Johnson", "J&J"],
    "MRK": ["Merck"],
    "XOM": ["Exxon", "ExxonMobil"],
    "HD": ["Home Depot"],
    "ADBE": ["Adobe"],
    "CSCO": ["Cisco"],
    "QCOM": ["Qualcomm"],
    "LLY": ["Eli Lilly", "Lilly"],
    "CMCSA": ["Comcast", "NBCUniversal"],
    "AVGO": ["Broadcom"],
    "PG": ["Procter & Gamble", "P&G"],
    "UNH": ["UnitedHealth"],
    "AMD": ["AMD", "Advanced Micro Devices"],
}

COMPANY_NAMES: dict[str, str] = {t: a[0] for t, a in ALIASES.items()}


@dataclass(frozen=True)
class Splits:
    """Chronological splits (inclusive dates, session dates in New York time)."""

    train: tuple[str, str] = ("2021-01-04", "2022-06-30")
    val: tuple[str, str] = ("2022-07-01", "2022-12-30")
    test: tuple[str, str] = ("2023-01-03", "2023-12-29")


SPLITS = Splits()

MIN_ARTICLES_FOR_UNIVERSE = 150  # validated articles over 2021-2023
HISTORY_DAYS = 7                 # look-back for historical novelty
UNIT_MAX_TOKENS = 160            # cap on a news unit (title + lead)
# Which facts count for fact-level novelty: "all" = every rule-based fact in the unit; "company" =
# only facts in the headline/sentences that mention the company (or continue such a sentence).
# Chosen on the validation half-year by experiments/tune_selector.py (see results/selected_config.json).
FACT_SCOPE = "all"
try:  # the validation choice, once experiments/tune_selector.py has run
    import json as _json

    FACT_SCOPE = _json.loads((RESULTS / "selected_config.json").read_text()).get("fact_scope", FACT_SCOPE)
except (FileNotFoundError, ValueError):
    pass
BUDGETS = (128, 256, 512, 1024)  # token budgets studied


@dataclass
class SelectorParams:
    """Weights of the novelty-coverage objective (see select.py)."""

    w_cov: float = 1.0      # facility-location coverage of today's pool
    w_nov: float = 0.6      # modular reward for historical novelty
    w_rel: float = 0.3      # modular reward for entity relevance
    tau_hours: float = 12.0 # freshness half-life (hours before the open)
    cost_exp: float = 1.0   # r in gain / cost^r (Lin & Bilmes 2010)
    gate: bool = True       # v2: weight novelty/coverage by P(article is about the company)
    use_prior: bool = False # multiply the gate by a materiality prior (distilled LLM |sentiment|)
    novelty: str = "semantic"  # "semantic" (1 - max cosine) or "fact" (new facts vs. earlier reports)
    extra: dict = field(default_factory=dict)
