"""
Job  Description Cleaning Pipeline v4
Built with Claude Pro Max analysis of 500 stratified samples from 126,970 descriptions.

v2: Junk/placeholder detection, non-English detection, boilerplate removal, quality flags
v3: ftfy encoding fixes, fasttext lid language detection
v4: trafilatura HTML extraction, surgical boilerplate removal, no hard truncation

Key changes in v4:
- trafilatura for HTML-to-text (preserves structure, better than regex tag stripping)
- Boilerplate paragraphs are surgically removed instead of tail-chopping
- Removed 1500-char hard truncation (let embedding stage handle token limits)
- Added --max-length 0 as default (no truncation). Set > 0 to re-enable.

Dependencies:
    pip install ftfy fasttext-wheel trafilatura pandas fastparquet

Usage:
    python clean_job_descriptions.py --input /path/to/parquet --output /path/to/output
    python clean_job_descriptions.py --input-dir /path/to/dir --output-dir /path/to/output

    # Re-enable truncation if needed (e.g., for embedding)
    python clean_job_descriptions.py --input /path/to/parquet --max-length 2000

    # Custom language threshold (default 0.5)
    python clean_job_descriptions.py --input /path/to/parquet --lang-threshold 0.4

    # Custom lid model path
    python clean_job_descriptions.py --input /path/to/parquet --lid-model /path/to/lid.176.bin
"""

import argparse
import re
import os
import glob
import pandas as pd
from pathlib import Path

import ftfy
import fasttext
import trafilatura

# Suppress fasttext loading warning
fasttext.FastText.eprint = lambda x: None

# === FASTTEXT LANGUAGE MODEL (loaded once) ===
_lid_model = None
_lid_model_path = None

LID_MODEL_SEARCH_PATHS = [
    Path("lid.176.bin"),                             # current dir
    Path.home() / "models" / "lid.176.bin",          # ~/models/
    Path.home() / "lid.176.bin",                     # home dir
    Path("/tmp/lid.176.bin"),                         # /tmp fallback
]


def _get_lid_model(model_path: str = None) -> fasttext.FastText._FastText:
    """Load fasttext lid model (singleton)."""
    global _lid_model, _lid_model_path
    if _lid_model is not None and (model_path is None or _lid_model_path == model_path):
        return _lid_model

    if model_path:
        p = Path(model_path)
        if p.exists():
            _lid_model = fasttext.load_model(str(p))
            _lid_model_path = model_path
            return _lid_model
        raise FileNotFoundError(f"lid model not found at: {model_path}")

    for p in LID_MODEL_SEARCH_PATHS:
        if p.exists():
            _lid_model = fasttext.load_model(str(p))
            _lid_model_path = str(p)
            return _lid_model

    raise FileNotFoundError(
        "fasttext lid.176.bin not found. Download it:\n"
        "  wget https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin\n"
        f"Searched: {[str(p) for p in LID_MODEL_SEARCH_PATHS]}"
    )


# === JUNK PATTERNS (entire description is worthless) ===
JUNK_PATTERNS = [
    r'^(?:N/?A|TBD|TBA|UNAVAILABLE|unavailable|unavailableunavailable)$',
    r'^(?:No Selection){1,}$',
    r'^(?:Job Description|Job Details|Position Overview|POSITION OVERVIEW)\s*:?\s*$',
    r'^(?:Job Description\s*\n\s*(?:Description|x|TBD)\s*:?\s*)$',
    r'^(?:Apply\s*[Nn]ow|Click\s*[Hh]ere)[\s\S]{0,80}$',
    r'^[\s\S]*(?:Apply\s*[Nn]ow|Click\s*[Hh]ere)[\s\S]*Please\s+wait[\s\S]{0,20}$',
    r'^\s*(?:Start\s*\n?\s*Please wait\.?\.?\.?\s*)$',
    r'^\s*\*?\s*$',
    r'^\s*`+\s*$',
    r'^(?:Overview|Description)\s*:?\s*$',
    r'^(?:/span>|<span).*$',
    r'^\s*\[Not translated[^\]]*\]\s*$',
    r'^(?:Job description not provided|No description available)\s*$',
    r'^\w{1,20}\s*$',  # Single word under 20 chars (e.g. "Irving", "medallia")
]

# === BOILERPLATE PARAGRAPH PATTERNS (surgical removal — match individual paragraphs) ===
# These are applied per-paragraph and only remove the matched paragraph, not everything after.
BOILERPLATE_PARAGRAPH_PATTERNS = [
    # EEO / Equal Opportunity (single paragraph)
    r'.*(?:Equal Opportunity Employer|EOE\b|EEO\b).*',
    r'.*All qualified applicants will receive consideration.*',
    r'.*without regard to race,? color,? religion.*',
    r'.*Affirmative Action.*',
    r'.*(?:is committed to (?:creating )?(?:a )?divers(?:e|ity)).*',

    # Disability / Veteran disclaimers
    r'.*(?:protected veterans?|disabled individuals?|individuals with disabilities).*',
    r'.*reasonable accommodation.*',
    r'.*(?:disability|handicap).*(?:accommodation|accessible).*',

    # Drug-free / background check
    r'.*drug.?free workplace.*',
    r'.*(?:background check|pre-employment (?:screening|drug test)).*',

    # E-Verify
    r'.*E-Verify.*(?:registered trademark|right to work).*',
    r'.*(?:participate|participates) in E-Verify.*',

    # Apply now / CTAs
    r'.*(?:Apply [Nn]ow|Click [Hh]ere to [Aa]pply|Save (?:this )?[Jj]ob).*',

    # Legal disclaimers
    r'.*This job description is not (?:all inclusive|intended to be).*',
    r'.*reserves the right to (?:revise|modify|change).*',
    r'.*(?:Manage )?Cookie Preferences.*',
    r'.*By (?:choosing to continue|applying|submitting),? you (?:agree|consent|acknowledge).*',

    # Fraud warnings
    r'.*(?:never ask|does not ask).*(?:money|payment|fee).*',

    # Copyright / footer
    r'.*(?:\u00a9|Copyright)\s*\d{4}.*',

    # Company size / ranking paragraphs (Fortune rankings paired with employee/store counts)
    # High-precision: only removes paragraphs that are PURELY company fact-sheets
    r'.*(?:Fortune\s+\d{1,3}|publicly[- ]traded).*(?:employees?|team members?|stores?|retail locations?).*',
]

# Compiled paragraph patterns for performance
_BOILERPLATE_RE = [re.compile(p, re.IGNORECASE) for p in BOILERPLATE_PARAGRAPH_PATTERNS]

# Common boilerplate ending phrases (exact-ish matches — still tail-chop for these)
BOILERPLATE_ENDINGS = [
    "EOE Minorities / Females / Protected Veterans / Disabled",
    "AA/EOE/ADA/Veterans",
    "EOE/M/F/Vet/Disability",
    "EOE M/F/D/V",
    "EEO is the Law",
]

# === NOISE PATTERNS (inline removal) ===
NOISE_PATTERNS = [
    # Email addresses
    r'\b[\w.+-]+@[\w-]+\.[\w.-]+\b',
    # Job reference IDs
    r'(?:Req(?:uisition)?\s*(?:ID|#|Number)|Job\s*(?:ID|#|Number)|Position\s*(?:Id|ID|#))\s*:?\s*[\w-]+',
    # Hashtag labels
    r'#(?:LI-\w+|hiring|nowhiring|jobopening|careers?)\b',
    # UI navigation elements
    r'(?:Show more|Show less|Back to (?:Job|Search)|Close Window|View (?:All|More) Jobs)',
    r'(?:Save Job|Saved|Share this job|Print this page|Email this job)',
    # Additional Locations placeholder
    r'Additional Locations\s*:?\s*$',
]


def extract_content(text: str) -> str:
    """Extract main content from HTML or plain text using trafilatura.

    trafilatura is designed to extract the main content from web pages,
    classifying each paragraph independently as content vs boilerplate.
    Falls back to regex stripping if trafilatura returns nothing (plain text input).
    """
    if not text or not text.strip():
        return ""

    # Only use trafilatura if text looks like it contains HTML
    has_html = bool(re.search(r'<[a-zA-Z][^>]*>', text))

    if has_html:
        extracted = trafilatura.extract(
            text,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_recall=True,  # keep more content rather than less
        )
        if extracted and len(extracted) > 50:
            return extracted

    # Fallback: regex HTML stripping (for plain text or if trafilatura returns nothing)
    text = re.sub(r'<br\s*/?>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'</?(?:p|div|li|ul|ol|h[1-6]|span|table|tr|td|th|strong|em|b|i|a)[^>]*>', '\n', text, flags=re.IGNORECASE)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    text = text.replace('&nbsp;', ' ').replace('&#39;', "'").replace('&quot;', '"')
    return text


def fix_encoding(text: str) -> str:
    """Fix encoding issues: mojibake, bad quotes, unicode escapes, etc.

    ftfy handles cases the old regex approach missed:
    - â€™ -> '  (Windows-1252 interpreted as UTF-8)
    - Ã©  -> é  (double-encoded UTF-8)
    - â€œ -> "  (smart quotes from Word)
    - \\u00e9 -> é (unicode escapes)
    """
    return ftfy.fix_text(text, normalization="NFC")


def remove_urls(text: str) -> str:
    """Remove URLs."""
    return re.sub(r'https?://\S+|www\.\S+', '', text)


def is_non_english(text: str, threshold: float = 0.5) -> bool:
    """Detect non-English text using fasttext lid.176.bin.

    Improvements over the old character-counting approach:
    - Catches Latin-script non-English (Spanish, French, German, Portuguese)
    - Handles transliterated text and mixed-language descriptions
    - Uses a 176-language model trained on Wikipedia + Tatoeba

    Args:
        text: cleaned text to check
        threshold: minimum confidence for English (default 0.5).
                   Lower = keep more borderline text.
    """
    if not text.strip():
        return False

    # fasttext expects single-line input
    sample = text[:1000].replace("\n", " ").strip()
    if not sample:
        return False

    model = _get_lid_model()
    # fasttext.predict() is incompatible with NumPy 2.x (copy=False issue).
    # Use the pybind C binding directly to avoid np.array(copy=False).
    raw = model.f.predict(sample, 2, 0.0, "\n")  # returns list of (score, label) tuples
    if not raw:
        return False
    labels = [t[1] for t in raw]
    scores = [t[0] for t in raw]

    # labels look like ['__label__en', '__label__es']
    top_lang = labels[0].replace("__label__", "")
    top_score = scores[0]

    if top_lang == "en" and top_score >= threshold:
        return False  # English with sufficient confidence

    # If English is second with decent score, keep it (mixed-language posts)
    if len(labels) > 1:
        second_lang = labels[1].replace("__label__", "")
        second_score = scores[1]
        if second_lang == "en" and second_score >= threshold * 0.6:
            return False

    return True


def is_junk(text: str) -> bool:
    """Check if cleaned text is junk/placeholder content."""
    stripped = text.strip()
    if not stripped:
        return True
    if len(stripped) < 3:
        return True
    for pattern in JUNK_PATTERNS:
        if re.match(pattern, stripped, re.IGNORECASE | re.DOTALL):
            return True
    return False


def remove_boilerplate(text: str) -> str:
    """Surgically remove boilerplate paragraphs, keeping surrounding content.

    v4 approach: split into paragraphs, test each one independently, remove
    only the paragraphs that match boilerplate patterns. This preserves
    qualifications, responsibilities, and benefits that appear after an
    EEO statement in the middle of the description.
    """
    # Split into paragraphs (separated by blank lines or single newlines)
    paragraphs = re.split(r'\n\s*\n|\n', text)

    kept = []
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue

        is_boilerplate = False
        for pattern in _BOILERPLATE_RE:
            if pattern.fullmatch(stripped):
                is_boilerplate = True
                break

        if not is_boilerplate:
            kept.append(stripped)

    result = '\n\n'.join(kept)

    # Still trim known exact ending phrases (these are short terminal markers)
    for ending in BOILERPLATE_ENDINGS:
        idx = result.lower().rfind(ending.lower())
        if idx != -1 and idx > len(result) * 0.7:
            result = result[:idx].rstrip()

    return result


def remove_noise(text: str) -> str:
    """Remove inline noise patterns (emails, IDs, UI elements)."""
    for pattern in NOISE_PATTERNS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.MULTILINE)
    return text


def normalize_whitespace(text: str) -> str:
    """Clean up whitespace."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    # Normalize bullet styles
    text = re.sub(r'^[ \t]*[*\u2022\u00b7\u25aa\u25b8\u25ba\u2013\u2014][ \t]+', '- ', text, flags=re.MULTILINE)
    text = re.sub(r'[ \t]+', ' ', text)          # collapse spaces/tabs
    text = re.sub(r'\n{3,}', '\n\n', text)       # max 2 newlines
    text = re.sub(r'^\s+', '', text, flags=re.MULTILINE)  # leading whitespace per line
    return text.strip()


def classify_quality(text: str) -> str:
    """Classify description quality: good, low_quality, junk."""
    stripped = re.sub(r'\s+', ' ', text).strip()
    if not stripped:
        return "junk"
    if len(stripped) < 50:
        return "low_quality"
    # Check for placeholder patterns
    low_quality_indicators = [
        re.match(r'^(?:Position|Job)\s+(?:Type|Description|Details)\s*:', stripped, re.IGNORECASE) and len(stripped) < 100,
        'Please update here' in stripped,
        'Under Review' in stripped and len(stripped) < 200,
        stripped.startswith('For description') or stripped.startswith('Description can be found'),
        'position has been closed' in stripped.lower(),
        'Thanks for your interest' in stripped and 'closed' in stripped.lower(),
        re.match(r'^[\w\s,./()-]+$', stripped) and len(stripped) < 60 and '\n' not in text,
    ]
    if any(low_quality_indicators):
        return "low_quality"
    return "good"


def _detect_language(text: str) -> tuple:
    """Return (lang_code, confidence) for the given text."""
    sample = text[:1000].replace("\n", " ").strip()
    if not sample:
        return ("", 0.0)
    model = _get_lid_model()
    raw = model.f.predict(sample, 2, 0.0, "\n")
    if not raw:
        return ("", 0.0)
    top_lang = raw[0][1].replace("__label__", "")
    top_score = raw[0][0]
    return (top_lang, round(top_score, 4))


def _count_boilerplate_paragraphs(text: str) -> tuple:
    """Return (num_removed, removed_text) from boilerplate detection."""
    paragraphs = re.split(r'\n\s*\n|\n', text)
    removed = []
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue
        for pattern in _BOILERPLATE_RE:
            if pattern.fullmatch(stripped):
                removed.append(stripped)
                break
    return (len(removed), ' | '.join(removed)[:500])


# === JOB CORE SECTION EXTRACTION ===
# Identifies section headers in job descriptions and extracts only occupation-
# relevant content (Responsibilities, Requirements, Skills) while discarding
# company marketing (About Us, Culture) and Benefits sections.
#
# Research basis: O*NET methodology organizes occupations by work performed (duties),
# not company identity. Including company marketing in embeddings inflates within-
# occupation variance and harms HDBSCAN clustering (Decorte et al. 2022, Joveo 2023).

_JOB_CORE_HEADER_RE = re.compile(
    r'^(?:'
    # Responsibilities / Duties
    r'(?:(?:key|core|essential|primary|main|daily|major|job|role|position)\s+)?'
    r'(?:responsibilities|duties|accountabilities)'
    r'|what you(?:\'ll| will) do'
    r'|your role'
    r'|day in (?:the )?life'
    r'|(?:key )?functions?'
    r'|(?:job|role|position) (?:overview|summary|description)'
    r'|the opportunity'
    # Requirements / Qualifications
    r'|(?:(?:job|position|role|basic|minimum|required|key|essential)\s+)?(?:requirements?|qualifications?)'
    r'|what (?:we(?:\'re| are) looking for|you(?:\'ll| will) need|you bring)'
    r'|must[- ]haves?'
    r'|(?:required|preferred|technical|core)\s+(?:skills?|qualifications?|competencies)'
    r'|skills?(?: (?:and|&) experience)?'
    r'|competencies'
    r'|education(?: (?:requirements?|qualifications?|and experience))?'
    r'|experience(?: requirements?)?'
    r'|preferred(?: qualifications?| skills?)?'
    r'|nice[- ]to[- ]haves?'
    r'|bonus points'
    r')(?:\s*:)?\s*$',
    re.IGNORECASE
)

_COMPANY_HEADER_RE = re.compile(
    r'^(?:'
    r'about (?:us|the company|our company|the organization)'
    r'|who we are'
    r'|our (?:company|mission|vision|values|culture|story|team|brand)'
    r'|company (?:overview|background|history|profile)'
    r'|meet (?:the )?team'
    r'|why (?:join us|work (?:for|at|with) us|work here)'
    r'|why you(?:\'ll| will) (?:love|enjoy) (?:working here|this (?:job|role))'
    r'|(?:our )?culture'
    r'|life at \w+'
    r')(?:\s*:)?\s*$',
    re.IGNORECASE
)

_BENEFITS_HEADER_RE = re.compile(
    r'^(?:'
    r'(?:total )?(?:rewards?|compensation)(?: and benefits?)?'
    r'|(?:employee )?benefits?(?:\s+package)?'
    r'|what we offer'
    r'|perks?(?: and benefits?)?'
    r'|pay and benefits?'
    r')(?:\s*:)?\s*$',
    re.IGNORECASE
)


# === LEADING PARAGRAPH COMPANY INTRO DETECTION ===
# Kohlschutter et al. (2010) "Boilerplate Detection Using Shallow Text Features"
# WSDM 2010 — position-aware shallow text feature scoring.
# Only the first `max_paragraphs` (default 2) paragraphs are inspected.
# A paragraph is removed only when:
#   company signal count >= min_company_signals (default 2)  AND
#   zero job content signals are present                     AND
#   at least one paragraph will remain after removal

_CI_COMPANY_IDENTITY = re.compile(
    r'\b(?:is a|is an|are a|are the|is the)\b'
    r'.{0,80}'
    r'\b(?:leading|global|world|premier|innovative|award.winning|growing|fast.growing'
    r'|Fortune|publicly.traded|privately.held)\b'
    r'.{0,40}'
    r'\b(?:company|organization|organisation|provider|employer|firm'
    r'|corporation|enterprise|startup)\b',
    re.IGNORECASE | re.DOTALL
)

_CI_REVENUE = re.compile(
    r'\$[\d.,]+\s*(?:billion|million)\b.{0,80}(?:revenue|sales|funding|valuation|raised|valued|annual)'
    r'|with \$[\d.,]+\s*(?:billion|million)\b'
    r'|\b(?:more than|over|approximately)\s+[\d,]+\s+(?:employees|associates|team members)\b',
    re.IGNORECASE
)

_CI_MISSION = re.compile(
    r'\bour (?:mission|vision|values|purpose|passion|commitment|culture)\b'
    r'|\bour company\b'
    r'|\bwe (?:believe|stand for|are committed|strive to|aim to)\b',
    re.IGNORECASE
)

_CI_HISTORY = re.compile(
    r'\b(?:founded|established|started|incorporated|launched)\s+in\s+\d{4}\b'
    r'|\bsince\s+(?:19|20)\d{2}\b',
    re.IGNORECASE
)

_CI_GEOGRAPHY = re.compile(
    r'\b(?:operations?|offices?|facilities|presence)\s+(?:in|across)\s+\d+\s+'
    r'(?:countries|states|continents)\b'
    r'|\bheadquartered in\b',
    re.IGNORECASE
)

_CI_RANKING = re.compile(
    r'\b(?:one of the (?:largest|top|leading)|largest|premier|top[- ]\d+'
    r'|world.?class|industry.?leading|market.?leading)\b'
    r'.{0,60}'
    r'\b(?:provider|employer|company|manufacturer|distributor|supplier|firm)\b',
    re.IGNORECASE
)

_CI_INVESTMENT = re.compile(
    r'\b(?:unicorn|valued at \$|raised over \$|raised \$|series [A-Z] funding'
    r'|VC.backed|venture.backed|backed by .{3,30} (?:capital|ventures|partners))\b',
    re.IGNORECASE
)

_COMPANY_INTRO_SIGNALS = [
    _CI_COMPANY_IDENTITY, _CI_REVENUE, _CI_MISSION,
    _CI_HISTORY, _CI_GEOGRAPHY, _CI_RANKING, _CI_INVESTMENT,
]

# Job content signals — ANY match prevents removal of that paragraph
_CI_JOB_SECOND_PERSON = re.compile(
    r"\byou(?:'ll| will| would| should| are| can| get| have| need| must| may)\b"
    r"|\byour (?:role|responsibilities|duties|experience|skills|background)\b",
    re.IGNORECASE
)

_CI_JOB_RESPONSIBILITIES = re.compile(
    r'\b(?:responsible for|accountable for|in charge of)\b'
    r'|\bresponsibilities (?:include|are|will|involve)\b',
    re.IGNORECASE
)

_CI_JOB_REQUIREMENTS = re.compile(
    r'\b(?:requirements?:|qualifications?:|\brequired(?:\s+qualifications?)?\b)'
    r'|\b(?:must have|should have|minimum (?:of )?\d+)\b'
    r'|\b\d+\+? years? (?:of )?(?:experience|work)\b',
    re.IGNORECASE
)

_CI_JOB_ROLE_CONTEXT = re.compile(
    r'\b(?:this (?:role|position|job)|the (?:successful )?candidate)\b'
    r'|\bwe (?:are looking for|are seeking|seek|require|are hiring)\b',
    re.IGNORECASE
)

_JOB_CONTENT_SIGNALS = [
    _CI_JOB_SECOND_PERSON, _CI_JOB_RESPONSIBILITIES,
    _CI_JOB_REQUIREMENTS, _CI_JOB_ROLE_CONTEXT,
]


def _classify_section_header(line: str) -> str:
    """Classify a section header line as job_core, company, benefits, or unknown."""
    s = line.strip()
    if _JOB_CORE_HEADER_RE.match(s):
        return 'job_core'
    if _COMPANY_HEADER_RE.match(s):
        return 'company'
    if _BENEFITS_HEADER_RE.match(s):
        return 'benefits'
    return 'unknown'


def _is_section_header(line: str) -> bool:
    """Return True if the line looks like a section header."""
    s = line.strip()
    if not s or len(s) > 80:
        return False
    if _JOB_CORE_HEADER_RE.match(s) or _COMPANY_HEADER_RE.match(s) or _BENEFITS_HEADER_RE.match(s):
        return True
    # Generic: ALL-CAPS line of 4-60 chars (e.g. "RESPONSIBILITIES", "ABOUT THE COMPANY")
    if 4 <= len(s) <= 60 and re.match(r'^[A-Z][A-Z\s&/()\'-]{3,}$', s):
        return True
    # Generic: title-case short line ending with colon (e.g. "Key Skills:")
    if s.endswith(':') and len(s) <= 50 and s[0].isupper() and '\n' not in s:
        return True
    return False


def extract_job_core(text: str) -> tuple:
    """Extract occupation-relevant sections from a cleaned job description.

    Detects section headers and removes company marketing sections (About Us,
    Culture) and Benefits sections while keeping Responsibilities, Requirements,
    Skills, and other occupation-defining content.

    Only activates when BOTH conditions are true:
    1. At least one job_core section is detected (Responsibilities, Requirements, etc.)
    2. At least one company/benefits section is detected (something to remove)

    Falls back to returning the full text when structure is unclear, ensuring
    we never accidentally discard occupation-relevant content.

    Research basis:
    - O*NET organises occupations by work performed (duties sections are most
      occupation-predictive): BLS SOC Manual 2018
    - Removing company context improves within-occupation embedding coherence:
      Decorte et al. (2022) JobBERT; Joveo production system (2023)
    - Conservative fallback aligns with Hindawi TSHD algorithm best practice

    Returns:
        (extracted_text: str, meta: dict)
        meta keys: method, job_core_sections, excluded_sections,
                   company_sections_found, benefits_sections_found
    """
    lines = text.split('\n')
    sections = []   # list of (header_str, class_str, content_str)
    current_header = None
    current_class = 'preamble'
    current_lines = []

    for line in lines:
        if line.strip() and _is_section_header(line):
            sections.append((current_header, current_class, '\n'.join(current_lines).strip()))
            current_header = line.strip()
            current_class = _classify_section_header(line)
            current_lines = []
        else:
            current_lines.append(line)

    sections.append((current_header, current_class, '\n'.join(current_lines).strip()))

    job_core = [(h, c) for h, cls, c in sections if cls == 'job_core' and c.strip()]
    company  = [(h, c) for h, cls, c in sections if cls == 'company'  and c.strip()]
    benefits = [(h, c) for h, cls, c in sections if cls == 'benefits' and c.strip()]

    meta = {
        'method': 'full_text',
        'job_core_sections': [],
        'excluded_sections': [],
        'company_sections_found': len(company),
        'benefits_sections_found': len(benefits),
    }

    # Only extract when we have job_core sections AND sections worth removing
    if not job_core or not (company or benefits):
        return (text, meta)

    # Build extracted text from job_core and unknown sections only
    # (preamble, company, and benefits sections are excluded)
    parts = []
    for header, cls, content in sections:
        if cls in ('job_core', 'unknown'):
            if header:
                parts.append(header)
            if content:
                parts.append(content)

    extracted = '\n\n'.join(p for p in parts if p.strip())

    if not extracted.strip():
        return (text, meta)   # Safety: never return empty text

    meta['method'] = 'section_extraction'
    meta['job_core_sections'] = [h for h, _ in job_core if h]
    meta['excluded_sections'] = (
        [h for h, _ in company if h] + [h for h, _ in benefits if h]
    )
    return (extracted, meta)


def remove_company_intro_paragraphs(text: str,
                                     max_paragraphs: int = 2,
                                     min_company_signals: int = 1) -> tuple:
    """Remove company introduction paragraphs from the start of a job description.

    Applies position-aware shallow text feature scoring per Kohlschutter et al.
    (2010) "Boilerplate Detection Using Shallow Text Features", WSDM 2010.
    Only the first `max_paragraphs` paragraphs are inspected (company intros
    appear exclusively at the top of job postings).

    A paragraph is removed only when:
    - company signal count >= min_company_signals (default 1; any single company
      signal in the first paragraph is strong evidence of boilerplate)
    - AND zero job content signals are present (job signals act as the primary
      safety net against false positives)
    - AND at least one paragraph will remain after removal

    Returns: (cleaned_text: str, paragraphs_removed: int)
    """
    paragraphs = re.split(r'\n\s*\n', text.strip())

    if len(paragraphs) <= 1:
        return (text, 0)   # Never remove the only paragraph

    to_keep = list(paragraphs)
    removed_count = 0

    for i in range(min(max_paragraphs, len(paragraphs))):
        para = paragraphs[i].strip()
        if len(para) < 40:
            continue

        company_count = sum(1 for sig in _COMPANY_INTRO_SIGNALS if sig.search(para))
        has_job = any(sig.search(para) for sig in _JOB_CONTENT_SIGNALS)

        if company_count >= min_company_signals and not has_job:
            to_keep[i] = ''
            removed_count += 1

    remaining = [p for p in to_keep if p.strip()]
    if not remaining:
        return (text, 0)   # Safety: never return empty

    return ('\n\n'.join(remaining), removed_count)


def clean_description(text: str, max_length: int = 0,
                      lang_threshold: float = 0.5,
                      extract_core: bool = True) -> str:
    """Full cleaning pipeline for a single job description.
    Returns cleaned text. Empty string means junk/non-english.

    Args:
        text: raw job description (may contain HTML)
        max_length: max chars to keep (0 = no limit). Truncation happens
                    at a sentence boundary if enabled.
        lang_threshold: min confidence for English detection (default 0.5)
        extract_core: if True (default), apply section-based extraction to
                      remove company marketing (About Us, Culture) and Benefits
                      sections, keeping only occupation-relevant content.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    text = fix_encoding(text)
    text = extract_content(text)
    text = remove_urls(text)
    text = remove_boilerplate(text)
    if extract_core:
        text, _ = extract_job_core(text)
        text, _ = remove_company_intro_paragraphs(text)
    text = remove_noise(text)
    text = normalize_whitespace(text)

    # Check for non-English
    if is_non_english(text, threshold=lang_threshold):
        return ""

    # Check for junk
    if is_junk(text):
        return ""

    # Short text that's mostly boilerplate keywords = junk
    if len(text) < 150 and re.search(
        r'Equal Opportunity|Affirmative Action|EOE|EEO',
        text, re.IGNORECASE
    ):
        return ""

    # Optional truncation (disabled by default in v4)
    if max_length > 0 and len(text) > max_length:
        truncated = text[:max_length]
        # Find last sentence end
        last_period = max(truncated.rfind('.'), truncated.rfind('\n'))
        if last_period > max_length * 0.7:
            text = truncated[:last_period + 1]
        else:
            text = truncated

    return text


def clean_description_detailed(text: str, max_length: int = 0,
                               lang_threshold: float = 0.5,
                               extract_core: bool = True) -> dict:
    """Full cleaning pipeline returning detailed diagnostics per row.

    Returns a dict with all diagnostic columns for analysis.
    """
    result = {
        "cleaned": "",
        "original_len": 0,
        "cleaned_len": 0,
        "chars_removed": 0,
        "reduction_pct": 0.0,
        "has_html": False,
        "encoding_fixed": False,
        "lang": "",
        "lang_confidence": 0.0,
        "boilerplate_paragraphs_removed": 0,
        "boilerplate_text": "",
        "filter_reason": "",
        "quality": "",
        "extraction_method": "",
        "core_sections_kept": "",
        "core_sections_removed": "",
        "company_intro_removed": 0,
    }

    if not isinstance(text, str) or not text.strip():
        result["filter_reason"] = "empty"
        result["quality"] = "junk"
        return result

    original = text
    result["original_len"] = len(original)
    result["has_html"] = bool(re.search(r'<[a-zA-Z][^>]*>', text))

    # Fix encoding
    text = fix_encoding(text)
    result["encoding_fixed"] = (text != original)

    # Extract content (HTML or fallback)
    text = extract_content(text)
    text = remove_urls(text)

    # Count boilerplate before removing
    bp_count, bp_text = _count_boilerplate_paragraphs(text)
    result["boilerplate_paragraphs_removed"] = bp_count
    result["boilerplate_text"] = bp_text

    text = remove_boilerplate(text)
    if extract_core:
        text, core_meta = extract_job_core(text)
        result["extraction_method"] = core_meta["method"]
        result["core_sections_kept"] = ", ".join(core_meta["job_core_sections"])
        result["core_sections_removed"] = ", ".join(core_meta["excluded_sections"])
        text, intro_removed = remove_company_intro_paragraphs(text)
        result["company_intro_removed"] = intro_removed
    text = remove_noise(text)
    text = normalize_whitespace(text)

    # Language detection (always run, even if filtering)
    lang, conf = _detect_language(text)
    result["lang"] = lang
    result["lang_confidence"] = conf

    # Check for non-English
    if is_non_english(text, threshold=lang_threshold):
        result["filter_reason"] = f"non_english:{lang}"
        result["quality"] = "junk"
        return result

    # Check for junk
    if is_junk(text):
        result["filter_reason"] = "junk_pattern"
        result["quality"] = "junk"
        return result

    # Short boilerplate-only text
    if len(text) < 150 and re.search(
        r'Equal Opportunity|Affirmative Action|EOE|EEO',
        text, re.IGNORECASE
    ):
        result["filter_reason"] = "boilerplate_only"
        result["quality"] = "junk"
        return result

    # Optional truncation
    if max_length > 0 and len(text) > max_length:
        truncated = text[:max_length]
        last_period = max(truncated.rfind('.'), truncated.rfind('\n'))
        if last_period > max_length * 0.7:
            text = truncated[:last_period + 1]
        else:
            text = truncated

    result["cleaned"] = text
    result["cleaned_len"] = len(text)
    result["chars_removed"] = result["original_len"] - len(text)
    result["reduction_pct"] = round(
        (1 - len(text) / result["original_len"]) * 100, 1
    ) if result["original_len"] > 0 else 0.0
    result["quality"] = classify_quality(text)
    return result


def process_file(input_path: str, output_path: str, max_length: int = 0,
                 lang_threshold: float = 0.5, diagnostics: bool = False,
                 extract_core: bool = True) -> dict:
    """Process a single parquet file.

    Args:
        diagnostics: if True, output includes all diagnostic columns and
                     keeps ALL rows (including filtered) for analysis.
        extract_core: if True (default), apply section-based extraction to
                      remove company marketing and benefits sections.
    """
    df = pd.read_parquet(input_path, engine="fastparquet")

    original_count = len(df)
    original_chars = df['JOB_DESCRIPTION'].dropna().str.len().sum()

    if diagnostics:
        # Detailed mode: return all columns for every row
        diag_rows = df['JOB_DESCRIPTION'].apply(
            lambda x: clean_description_detailed(x, max_length=max_length,
                                                 lang_threshold=lang_threshold,
                                                 extract_core=extract_core)
        )
        diag_df = pd.DataFrame(diag_rows.tolist())

        df['JOB_DESCRIPTION_CLEAN'] = diag_df['cleaned']
        df['ORIGINAL_LEN'] = diag_df['original_len']
        df['CLEANED_LEN'] = diag_df['cleaned_len']
        df['CHARS_REMOVED'] = diag_df['chars_removed']
        df['REDUCTION_PCT'] = diag_df['reduction_pct']
        df['HAS_HTML'] = diag_df['has_html']
        df['ENCODING_FIXED'] = diag_df['encoding_fixed']
        df['LANG'] = diag_df['lang']
        df['LANG_CONFIDENCE'] = diag_df['lang_confidence']
        df['BOILERPLATE_REMOVED'] = diag_df['boilerplate_paragraphs_removed']
        df['BOILERPLATE_TEXT'] = diag_df['boilerplate_text']
        df['FILTER_REASON'] = diag_df['filter_reason']
        df['QUALITY'] = diag_df['quality']
        df['EXTRACTION_METHOD'] = diag_df['extraction_method']
        df['CORE_SECTIONS_KEPT'] = diag_df['core_sections_kept']
        df['CORE_SECTIONS_REMOVED'] = diag_df['core_sections_removed']
        df['COMPANY_INTRO_REMOVED'] = diag_df['company_intro_removed']
        df['KEPT'] = df['FILTER_REASON'] == ''

        cleaned_chars = df.loc[df['KEPT'], 'CLEANED_LEN'].sum()

        # Save ALL rows with all diagnostic columns
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        out_cols = ['JOB_HASH', 'JOB_DESCRIPTION', 'JOB_DESCRIPTION_CLEAN',
                    'ORIGINAL_LEN', 'CLEANED_LEN', 'CHARS_REMOVED', 'REDUCTION_PCT',
                    'HAS_HTML', 'ENCODING_FIXED', 'LANG', 'LANG_CONFIDENCE',
                    'BOILERPLATE_REMOVED', 'BOILERPLATE_TEXT', 'FILTER_REASON',
                    'QUALITY', 'EXTRACTION_METHOD', 'CORE_SECTIONS_KEPT',
                    'CORE_SECTIONS_REMOVED', 'COMPANY_INTRO_REMOVED', 'KEPT']
        df[out_cols].to_parquet(output_path, engine="fastparquet", compression="snappy")

        return {
            "input": input_path,
            "output": output_path,
            "original_rows": original_count,
            "cleaned_rows": int(df['KEPT'].sum()),
            "removed": int((~df['KEPT']).sum()),
            "original_chars": original_chars,
            "cleaned_chars": cleaned_chars,
            "reduction_pct": (1 - cleaned_chars / original_chars) * 100 if original_chars > 0 else 0,
        }

    else:
        # Standard mode: lean output
        df['JOB_DESCRIPTION_CLEAN'] = df['JOB_DESCRIPTION'].apply(
            lambda x: clean_description(x, max_length=max_length,
                                        lang_threshold=lang_threshold,
                                        extract_core=extract_core)
        )
        df['QUALITY'] = df['JOB_DESCRIPTION_CLEAN'].apply(classify_quality)

        # Remove empty/junk results (keep low_quality for now, let downstream decide)
        df = df[df['JOB_DESCRIPTION_CLEAN'].str.len() > 50]

        # Remove exact duplicates (keep first)
        df = df.drop_duplicates(subset=['JOB_DESCRIPTION_CLEAN'], keep='first')

        cleaned_chars = df['JOB_DESCRIPTION_CLEAN'].str.len().sum()

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df[['JOB_HASH', 'JOB_DESCRIPTION_CLEAN']].rename(
            columns={'JOB_DESCRIPTION_CLEAN': 'JOB_DESCRIPTION'}
        ).to_parquet(output_path, engine="fastparquet", compression="snappy")

        return {
            "input": input_path,
            "output": output_path,
            "original_rows": original_count,
            "cleaned_rows": len(df),
            "removed": original_count - len(df),
            "original_chars": original_chars,
            "cleaned_chars": cleaned_chars,
            "reduction_pct": (1 - cleaned_chars / original_chars) * 100 if original_chars > 0 else 0,
        }


def main():
    parser = argparse.ArgumentParser(description="Clean job descriptions")
    parser.add_argument("--input", help="Single input parquet file")
    parser.add_argument("--input-dir", help="Directory of parquet files")
    parser.add_argument("--output", help="Single output parquet file")
    parser.add_argument("--output-dir", help="Output directory for cleaned files")
    parser.add_argument("--max-length", type=int, default=0,
                        help="Max chars per description (default: 0 = no limit)")
    parser.add_argument("--lang-threshold", type=float, default=0.5,
                        help="Min confidence for English detection (default: 0.5). Lower keeps more borderline text.")
    parser.add_argument("--lid-model", type=str, default=None,
                        help="Path to fasttext lid.176.bin model file")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Output all diagnostic columns (keeps all rows including filtered)")
    parser.add_argument("--no-extract-core", action="store_true",
                        help="Disable section-based extraction (keep full cleaned text)")
    args = parser.parse_args()

    extract_core = not args.no_extract_core

    # Pre-load lid model so it fails fast if missing
    _get_lid_model(args.lid_model)
    print(f"Loaded lid model: {_lid_model_path}")
    print(f"Language threshold: {args.lang_threshold}")
    print(f"Max length: {'unlimited' if args.max_length == 0 else args.max_length}")
    print(f"Section extraction: {'ON' if extract_core else 'OFF'}")
    if args.diagnostics:
        print("Diagnostics mode: ON (all rows + columns preserved)")

    if args.input:
        output = args.output or args.input.replace('.parquet', '_cleaned.parquet')
        if args.diagnostics and output == args.input.replace('.parquet', '_cleaned.parquet'):
            output = args.input.replace('.parquet', '_diagnostics.parquet')
        stats = process_file(args.input, output, args.max_length, args.lang_threshold,
                             args.diagnostics, extract_core=extract_core)
        print(f"Processed: {stats['original_rows']:,} -> {stats['cleaned_rows']:,} rows "
              f"({stats['removed']:,} removed, {stats['reduction_pct']:.1f}% char reduction)")

    elif args.input_dir:
        output_dir = args.output_dir or os.path.join(args.input_dir, "cleaned")
        files = sorted(glob.glob(os.path.join(args.input_dir, "*.parquet")))
        print(f"Processing {len(files)} files...")

        total_stats = {"original_rows": 0, "cleaned_rows": 0, "original_chars": 0, "cleaned_chars": 0}
        for i, f in enumerate(files):
            out_path = os.path.join(output_dir, os.path.basename(f))
            stats = process_file(f, out_path, args.max_length, args.lang_threshold,
                                 args.diagnostics, extract_core=extract_core)
            for k in total_stats:
                total_stats[k] += stats[k]
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(files)}] {stats['original_rows']:,} -> {stats['cleaned_rows']:,}")

        reduction = (1 - total_stats['cleaned_chars'] / total_stats['original_chars']) * 100
        print(f"\nDone! {total_stats['original_rows']:,} -> {total_stats['cleaned_rows']:,} rows "
              f"({reduction:.1f}% char reduction)")


if __name__ == "__main__":
    main()
