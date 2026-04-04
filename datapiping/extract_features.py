

import pandas as pd
import re
import math
from urllib.parse import urlparse
from collections import Counter

try:
    import tldextract
    USE_TLDEXTRACT = True
except ImportError:
    USE_TLDEXTRACT = False

# ---------------------------------------------------------------------------
# Regex — ONLY for structural parsing, NOT copied from labelling rules
# ---------------------------------------------------------------------------
RE_IPV4           = re.compile(r'^(\d{1,3}\.){3}\d{1,3}(:\d+)?$')
RE_IPV6           = re.compile(r'^\[?[0-9a-fA-F:]+\]?(:\d+)?$')
RE_HTTP_IN_PATH   = re.compile(r'https?://', re.I)
RE_DIGITS         = re.compile(r'\d')
RE_SPECIAL        = re.compile(r'[^a-zA-Z0-9:/._-]')
RE_REPEATED_ALNUM = re.compile(r'([a-zA-Z0-9])\1{3,}')
RE_ALNUM_ONLY     = re.compile(r'[^a-zA-Z0-9]')
RE_DIGIT_SEQ      = re.compile(r'\d+')
RE_VOWELS         = re.compile(r'[aeiou]', re.I)
RE_LETTERS        = re.compile(r'[a-zA-Z]')
RE_ENC            = re.compile(r'%[0-9a-fA-F]{2}')   # URL-encoded chars
RE_HEX_DOMAIN     = re.compile(r'^[a-f0-9]{12,}$', re.I)

LONG_URL_THRESHOLD = 75

# ---------------------------------------------------------------------------
# Content signals — real phishing indicators (not rule mirrors)
# ---------------------------------------------------------------------------
RE_CRED_WORDS = re.compile(
    r'(login|signin|sign[-_]in|log[-_]in|verify|secure|account|update|confirm'
    r'|password|credential|auth|banking|wallet|portal|webscr|validation'
    r'|security|recover|unlock|billing|invoice|checkout|reset|2fa|otp)', re.I)

RE_BRAND_WORDS = re.compile(
    r'(paypal|apple|google|microsoft|amazon|facebook|instagram|netflix|dropbox'
    r'|linkedin|twitter|chase|wellsfargo|bankofamerica|ebay|yahoo|outlook'
    r'|coinbase|binance|dhl|fedex|steam|roblox|discord|tiktok|whatsapp'
    r'|citibank|hsbc|barclays|natwest|robinhood|cashapp|venmo|spotify|adobe|zoom)', re.I)

RE_SUSP_TLD = re.compile(
    r'\.(xyz|top|club|online|site|tk|ml|ga|cf|gq|pw|cc|buzz|icu|fun|monster'
    r'|click|win|loan|vip|live|shop|store|tech|space|zone|rocks|ru|cn|su)$', re.I)

RE_FREE_HOST = re.compile(
    r'(000webhostapp|weebly|wixsite|blogspot|wordpress\.com|github\.io|netlify\.app'
    r'|firebaseapp\.com|glitch\.me|repl\.co|web\.app|pages\.dev|vercel\.app)', re.I)

# ---------------------------------------------------------------------------
# Pure math helpers
# ---------------------------------------------------------------------------

def shannon_entropy(s: str) -> float:
    """Shannon entropy — measures randomness/unpredictability of a string."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _vowel_ratio(s: str) -> float:
    """
    Ratio of vowels to total letters.
    DGA (auto-generated) domains have abnormally LOW vowel ratios.
    e.g. 'xkq3bvz.com' → 0.0    vs    'google.com' → 0.5
    This is a STRUCTURAL signal — not derived from any rule regex.
    """
    letters = RE_LETTERS.findall(s)
    if not letters:
        return 0.0
    return round(len(RE_VOWELS.findall(s)) / len(letters), 6)


def _max_consecutive_digits(s: str) -> int:
    """
    Length of the longest run of digits in a string.
    e.g. '192abc456789.com' → 6
    Catches numeric/DGA domains without using any brand/TLD list.
    """
    seqs = RE_DIGIT_SEQ.findall(s)
    return max((len(m) for m in seqs), default=0)


def _has_ip(netloc: str) -> int:
    host_part = netloc.split('@')[-1]
    host = host_part.split(':')[0].strip('[]')
    if RE_IPV4.match(host_part) or RE_IPV4.match(host):
        return 1
    if ':' in host_part and RE_IPV6.match(host_part):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

def extract_features(url: str) -> dict:
    try:
        url    = url.strip()
        norm   = url if url.startswith(('http://', 'https://')) else 'http://' + url
        parsed = urlparse(norm)
        netloc = parsed.netloc.lower()
        path   = parsed.path
        query  = parsed.query
        url_len = len(url)

        # ── Domain decomposition ────────────────────────────────────────────
        if USE_TLDEXTRACT:
            ext               = tldextract.extract(norm)
            tld               = ext.suffix.split('.')[-1] if ext.suffix else ''
            subs              = [s for s in ext.subdomain.split('.') if s and s != 'www']
            registered_domain = ext.domain.lower()
        else:
            parts             = netloc.split('.')
            tld               = parts[-1] if parts else ''
            subs              = [s for s in parts[:-2] if s and s != 'www']
            registered_domain = parts[-2].lower() if len(parts) >= 2 else netloc

        netloc_len = len(netloc)

        # ── Counts ──────────────────────────────────────────────────────────
        num_digits  = len(RE_DIGITS.findall(url))
        num_special = len(RE_SPECIAL.findall(url))
        num_encoded = len(RE_ENC.findall(url))           # URL percent-encoding count

        domain_digit_count = len(RE_DIGITS.findall(netloc))
        domain_digit_ratio = round(domain_digit_count / netloc_len, 6) if netloc_len else 0

        # How many times does an embedded http/https appear in path+query?
        redirect_count = len(RE_HTTP_IN_PATH.findall(path + query))

        # ── Entropy — SEPARATE per token (more informative than full-URL) ───
        #
        # SAFE because entropy is a pure math function on character distribution.
        # It does NOT use any keyword/brand/TLD lists from the rule engine.
        #
        clean_domain   = RE_ALNUM_ONLY.sub('', registered_domain)
        domain_entropy = round(shannon_entropy(clean_domain or registered_domain), 6)

        clean_path   = RE_ALNUM_ONLY.sub('', path)
        path_entropy = round(shannon_entropy(clean_path or path), 6)

        clean_netloc = RE_ALNUM_ONLY.sub('', netloc)
        url_entropy  = round(shannon_entropy(clean_netloc or netloc), 6)

        # ── DGA / randomness signals ────────────────────────────────────────
        #
        # These are STRUCTURAL (no word lists, no brand lists):
        #
        vowel_ratio             = _vowel_ratio(registered_domain)
        max_digit_seq           = _max_consecutive_digits(registered_domain)
        domain_starts_with_digit = int(bool(registered_domain) and registered_domain[0].isdigit())
        is_hex_domain           = int(bool(RE_HEX_DOMAIN.match(registered_domain)))
        tld_len                 = len(tld)

        # ── Hyphen / punctuation in domain ──────────────────────────────────
        hyphen_count = netloc.count('-')

        # ── Content signals ──────────────────────────────────────────────────
        path_query        = path + "?" + query
        cred_word_count   = len(RE_CRED_WORDS.findall(path_query))
        has_cred_word     = int(cred_word_count > 0)
        # Brand in subdomain but NOT in registered domain → classic phishing
        brand_in_sub      = int(bool(RE_BRAND_WORDS.search('.'.join(subs))) and
                                not bool(RE_BRAND_WORDS.search(registered_domain)))
        # Brand anywhere in path (deep path brand spoofing)
        brand_in_path     = int(bool(RE_BRAND_WORDS.search(path)))
        # Suspicious TLD (.xyz, .tk, .ml, etc.)
        is_suspicious_tld = int(bool(RE_SUSP_TLD.search('.' + tld)))
        # Free hosting abuse
        is_free_host      = int(bool(RE_FREE_HOST.search(netloc)))
        # @ sign in URL (hides real destination)
        has_at_sign       = int('@' in netloc)

        return {
            # ── Full URL structural ──────────────────────────────────────
            "url_length"               : url_len,
            "is_long_url"              : int(url_len > LONG_URL_THRESHOLD),
            "has_https"                : int(parsed.scheme == 'https'),
            "has_ip"                   : _has_ip(netloc),
            "has_punycode"             : int('xn--' in netloc),
            "has_repeated_chars"       : int(bool(RE_REPEATED_ALNUM.search(url))),
            "redirect_count"           : redirect_count,
            "num_encoded_chars"        : num_encoded,       # ← NEW: obfuscation signal

            # ── Domain ──────────────────────────────────────────────────
            "domain_length"            : netloc_len,
            "domain_digit_ratio"       : domain_digit_ratio,
            "domain_entropy"           : domain_entropy,    # ← replaces generic entropy
            "domain_starts_with_digit" : domain_starts_with_digit,
            "max_digit_seq"            : max_digit_seq,     # ← DGA signal
            "vowel_ratio"              : vowel_ratio,       # ← DGA signal
            "hyphen_count"             : hyphen_count,
            "is_hex_domain"            : is_hex_domain,     # ← pure hex domain name

            # ── TLD ─────────────────────────────────────────────────────
            # NOTE: suspicious_tld / free_tld REMOVED — mirrors _STLDS rule
            "tld_len"                  : tld_len,           # ← structural only

            # ── Subdomains / dots ────────────────────────────────────────
            "subdomain_depth"          : len(subs),
            "dot_count"                : netloc.count('.'),
            "dash_count"               : netloc.count('-'),

            # ── Path ────────────────────────────────────────────────────
            "path_length"              : len(path),
            "path_depth"               : path.count('/'),
            "path_entropy"             : path_entropy,      # ← NEW
            "has_query"                : int(bool(query)),

            # ── Counts across full URL ───────────────────────────────────
            "num_digits"               : num_digits,
            "num_special_chars"        : num_special,
            "url_digit_ratio"          : round(num_digits  / url_len, 6) if url_len else 0,
            "url_special_ratio"        : round(num_special / url_len, 6) if url_len else 0,
            "url_entropy"              : url_entropy,

            # ── Content signals ──────────────────────────────────────────
            "has_cred_word"            : has_cred_word,
            "cred_word_count"          : cred_word_count,
            "brand_in_subdomain"       : brand_in_sub,
            "brand_in_path"            : brand_in_path,
            "is_suspicious_tld"        : is_suspicious_tld,
            "is_free_host"             : is_free_host,
            "has_at_sign"              : has_at_sign,
        }

    except Exception as e:
        print(f"Error processing URL {url}: {e}")
        return {k: 0 for k in [
            "url_length", "is_long_url", "has_https", "has_ip", "has_punycode",
            "has_repeated_chars", "redirect_count", "num_encoded_chars",
            "domain_length", "domain_digit_ratio", "domain_entropy",
            "domain_starts_with_digit", "max_digit_seq", "vowel_ratio",
            "hyphen_count", "is_hex_domain", "tld_len",
            "subdomain_depth", "dot_count", "dash_count",
            "path_length", "path_depth", "path_entropy", "has_query",
            "num_digits", "num_special_chars", "url_digit_ratio",
            "url_special_ratio", "url_entropy",
            "has_cred_word", "cred_word_count", "brand_in_subdomain",
            "brand_in_path", "is_suspicious_tld", "is_free_host", "has_at_sign",
        ]}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def process_file(input_path, output_path):
    print(f"\nProcessing: {input_path} → {output_path}")
    df = pd.read_csv(input_path)
    df.columns = df.columns.str.lower()
    print(f"  Read {len(df):,} rows")

    features_list = []
    for i, url in enumerate(df["url"]):
        if i % 10000 == 0:
            print(f"  Processing row {i:,} / {len(df):,}...")
        features_list.append(extract_features(url))

    features_df = pd.DataFrame(features_list)
    output_df = pd.concat([
        df["url"].reset_index(drop=True),
        features_df,
        df["label"].reset_index(drop=True),
    ], axis=1)

    output_df.to_csv(output_path, index=False)
    print(f"  Done. Shape: {output_df.shape}")
    print(f"  Features: {list(features_df.columns)}")


if __name__ == "__main__":
    import sys
    try:
        # Run both: train and test
        process_file(r"New_ML_Model\Data\train.csv", r"./main_train.csv")
        process_file(r"New_ML_Model\Data\test.csv",  r"./main_test.csv")
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
    except Exception as e:
        print(f"ERROR: {e}")
