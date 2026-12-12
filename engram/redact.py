"""Best-effort removal of credentials from text before it is stored.

Automatic capture saves whole conversations, which routinely contain pasted
API keys, tokens and connection strings. Everything committed by the hooks and
:class:`~engram.sdk.auto.MemorySession` passes through :func:`redact_secrets`.
This is a safety net, not a guarantee — it targets well-known credential
shapes and ``key=value`` assignments with secret-sounding names.
"""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"

_PATTERNS: list[re.Pattern[str]] = [
    # Provider-specific key shapes
    re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\b[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"),  # Stripe
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bnpm_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\b(?:xox[abposr]|xapp)-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    re.compile(r"\beng_[A-Za-z0-9_\-]{40,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    # Bearer / Basic authorization values
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/]{16,}=*"),
    re.compile(r"(?i)(\bbasic\s+)[A-Za-z0-9+/]{16,}=*"),
    # curl -u user:password
    re.compile(r"""((?:\s-u|--user)\s+["']?[^\s:"']{1,128}:)[^\s"']{1,256}"""),
    # Credentials embedded in URLs: scheme://user:password@host (bounded runs
    # keep matching linear on long inputs)
    re.compile(r"(?i)\b([a-z][a-z0-9+.\-]{0,20}://[^\s:/@]{1,256}:)[^\s@/]{1,256}(@)"),
]

_KEY_BEGIN = re.compile(r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----")
_KEY_END = re.compile(r"-----END [A-Z ]{0,40}PRIVATE KEY-----")
# A block with no END marker (a truncated paste) is cut at this length.
_MAX_KEY_CHARS = 8000

# NAME=value / "name": "value". The name is matched as one bounded token and
# judged in Python, which avoids regex backtracking on long dashed text. A
# quoted value is taken whole, so a passphrase with spaces is covered.
_ASSIGNMENT = re.compile(
    r"""(?<![\w-])([A-Za-z][\w-]{0,63})(\s{0,4}["']?\s{0,4}[:=]\s{0,4})"""
    r"""(?:"([^"\n]{4,256})"|'([^'\n]{4,256})'|([^\s"',;]{6,256}))""",
)
_PASSWORD_WORDS = frozenset({"password", "passwd", "pwd", "pass", "passphrase"})
_SECRET_WORDS = _PASSWORD_WORDS | {
    "secret", "token", "auth", "apikey", "credential", "credentials",
}
_SECRET_SUFFIXES = ("token", "secret", "password", "passwd", "apikey", "privatekey",
                    "accesskey", "secretkey")
# "token_budget", "password_file", "auth_url": settings about a secret, not one.
_BENIGN_LAST_PARTS = frozenset({
    "budget", "count", "counts", "limit", "limits", "usage", "type", "url", "uri",
    "endpoint", "length", "len", "size", "expiry", "expires", "ttl", "name", "file",
    "path", "header", "prefix", "required", "enabled", "method", "mode", "scheme",
})
# Values that are code or placeholders rather than the secret itself:
# data['token'], os.environ[...], get_token(), ${VAR}, $VAR, <your-key>.
_CODE_VALUE = re.compile(r"^(?:[A-Za-z_][\w.]*[\[(]|\$\{?\w+\}?$|<[^>]*>$|\{\{)")
_MAX_CHARS = 200_000


def _name_parts(name: str) -> list[str]:
    lowered = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower()
    return [p for p in re.split(r"[_\-]+", lowered) if p]


def _is_secret_name(name: str) -> bool:
    parts = _name_parts(name)
    if not parts or parts[-1] in _BENIGN_LAST_PARTS:
        return False
    if any(p in _SECRET_WORDS for p in parts):
        return True
    joined = "".join(parts)
    return joined.endswith(_SECRET_SUFFIXES) or any(
        k in joined for k in ("apikey", "privatekey", "accesskey", "clientsecret", "secretkey")
    )


def _looks_random(value: str) -> bool:
    # Letters and digits interleaved ("9f8a7b6c..."), unlike a readable value
    # that merely ends in a number ("created_at_desc_123456").
    if len(value) < 16:
        return False
    switches = sum(
        1 for a, b in zip(value, value[1:], strict=False)
        if a.isalnum() and b.isalnum() and a.isdigit() != b.isdigit()
    )
    return switches >= 3


def _should_redact(name: str, value: str, quoted: bool = False) -> bool:
    if _CODE_VALUE.match(value):
        return False
    parts = _name_parts(name)
    if _is_secret_name(name):
        if any(p in _PASSWORD_WORDS for p in parts):
            return True  # passwords can be anything, even a plain word or a PIN
        # "auth: required", "token: none", "max_tokens: 4096" are prose/settings.
        # A quoted value was written as a literal, so it is taken seriously.
        return quoted or not (value.isalpha() or value.isdigit())
    # *_KEY names (ENCRYPTION_KEY, SIGNING_KEY) are secrets only when the
    # value looks like one; "sort_key=name" and "primary_key=id" are not.
    return bool(parts) and parts[-1] == "key" and len(parts) > 1 and _looks_random(value)


def _redact_private_keys(text: str) -> str:
    """Replace PEM private key blocks in one linear pass."""
    out: list[str] = []
    position = 0
    while True:
        begin = _KEY_BEGIN.search(text, position)
        if begin is None:
            out.append(text[position:])
            return "".join(out)
        out.append(text[position:begin.start()])
        out.append(REDACTED)
        window_end = min(len(text), begin.end() + _MAX_KEY_CHARS)
        end = _KEY_END.search(text, begin.end(), window_end)
        position = end.end() if end is not None else window_end


def redact_secrets(text: str) -> str:
    if not text:
        return text
    if len(text) > _MAX_CHARS:
        return redact_secrets(text[:_MAX_CHARS]) + redact_secrets(text[_MAX_CHARS:])
    if "PRIVATE KEY-----" in text:
        text = _redact_private_keys(text)
    for pattern in _PATTERNS:
        if pattern.groups == 1:
            text = pattern.sub(lambda m: m.group(1) + REDACTED, text)
        elif pattern.groups == 2:
            text = pattern.sub(lambda m: m.group(1) + REDACTED + m.group(2), text)
        else:
            text = pattern.sub(REDACTED, text)

    def assignment(m: re.Match[str]) -> str:
        double, single, bare = m.group(3), m.group(4), m.group(5)
        value = double if double is not None else single if single is not None else bare
        if not _should_redact(m.group(1), value, quoted=bare is None):
            return m.group(0)
        quote = '"' if double is not None else "'" if single is not None else ""
        return f"{m.group(1)}{m.group(2)}{quote}{REDACTED}{quote}"

    return _ASSIGNMENT.sub(assignment, text)
