"""Deterministic plain-Latin rendering of already verified Telugu claims.

This is script conversion, not translation or a second answer generator.
It never touches quoted evidence, and unsupported Telugu signs fail closed.
Plain Roman Telugu does not have a single spelling standard; double vowels
make long vowels readable without requiring diacritics.
"""
from __future__ import annotations

import unicodedata as ud

VOWELS = dict(zip("అఆఇఈఉఊఋఌఎఏఐఒఓఔౠౡ",
                 ("a","aa","i","ee","u","oo","ru","lu","e","ee","ai","o","oo","au","roo","loo")))
CONSONANTS = dict(zip("కఖగఘఙచఛజఝఞటఠడఢణతథదధనపఫబభమయరఱలళఴవశషసహౘౙౚ",
                    ("k","kh","g","gh","ng","ch","chh","j","jh","ny","t","th","d","dh","n",
                     "t","th","d","dh","n","p","ph","b","bh","m","y","r","r","l","l","l","v",
                     "sh","sh","s","h","ts","dz","r")))
SIGNS = dict(zip("ాిీుూృౄెేైొోౌౢౣ",
                ("aa","i","ee","u","oo","ru","roo","e","ee","ai","o","oo","au","lu","loo")))
VIRAMA = "్"
JOINERS = {"\u200c", "\u200d"}
NASAL = {"ఀ","ఁ","ం","ఄ"}
LABIAL = set("పఫబభమ")
TELUGU_START, TELUGU_END = 0x0C00, 0x0C7F


def is_telugu(c: str) -> bool:
    return len(c)==1 and TELUGU_START <= ord(c) <= TELUGU_END


def romanize_verified_telugu(text: str) -> str:
    """Convert verified Telugu spelling to readable Roman Telugu.

    Preserve existing Latin words, numerals, punctuation, and ordering.
    Only consume vowel signs/virama attached to a consonant; malformed
    spelling and unsupported script characters are not guessed.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("invalid text for Telugu transliteration")
    text = ud.normalize("NFC", text)
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        nxt = text[i+1] if i+1 < len(text) else ""
        if c in CONSONANTS:
            out.append(CONSONANTS[c])
            if nxt == VIRAMA:
                i += 1
                if i+1 < len(text) and text[i+1] in JOINERS:
                    i += 1
            elif nxt in SIGNS:
                out.append(SIGNS[nxt])
                i += 1
            else:
                out.append("a")
        elif c in VOWELS:
            out.append(VOWELS[c])
        elif c in NASAL:
            out.append("m" if not nxt or nxt in LABIAL or not is_telugu(nxt)
                       else "n")
        elif c == "ః":
            out.append("h")
        elif c == "ఽ":
            out.append("'")
        elif c == "ౝ":
            out.append("n")
        elif is_telugu(c) and c.isdecimal():
            out.append(str(ud.decimal(c)))
        elif is_telugu(c) or c in JOINERS:
            raise ValueError(f"unsupported or unattached Telugu sign U+{ord(c):04X}")
        elif ud.category(c).startswith("L") and "LATIN" not in ud.name(c, ""):
            raise ValueError(f"non-Latin letter U+{ord(c):04X} in verified Telugu claim")
        else:
            out.append(c)
        i += 1
    result = "".join(out)
    # Capitalize only a sentence-leading conversion, never an original name.
    if is_telugu(text.lstrip()[0]) and ud.category(text.lstrip()[0]).startswith("L"):
        p = len(result) - len(result.lstrip())
        result = result[:p] + result[p:p+1].upper() + result[p+1:]
    if any(is_telugu(c) for c in result) or not any(c.isalpha() or c.isdecimal() for c in result):
        raise ValueError("Roman Telugu script conversion incomplete")
    return result
