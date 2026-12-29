import re, unicodedata
import ftfy

# Characters that a UTF-8 "continuation byte" (0x80-0xBF) turns into when misread as Windows-1252
_CONT = ''.join(bytes([b]).decode('cp1252') if b not in (0x81, 0x8D, 0x8F, 0x90, 0x9D) else chr(b)
                for b in range(0x80, 0xC0))
_CONT_CLASS = '[' + re.escape(_CONT) + ']'

def clean_text(text: str) -> str:
    """Repair garbled characters (text saved in one encoding, read in another) and
    turn 'fancy font' letters (e.g. 𝙷𝚘𝚖𝚎𝚠𝚘𝚛𝚔) into plain letters."""
    t = str(text)
    if '\x9d' not in t:   # an invisible byte that copying sometimes loses; put it back where it must be
        t = re.sub('ð(?!\x9d)', 'ð\x9d', t)                                   # fancy-font letters, byte 2
        t = re.sub('(ð\x9d' + _CONT_CLASS + ')(?!' + _CONT_CLASS + ')', '\\1\x9d', t)  # byte 4
        t = re.sub(r'â€(?=[\s.,!?;:)]|$)', 'â€\x9d', t)                        # closing quote mark
    t = ftfy.fix_text(t)
    t = unicodedata.normalize('NFKC', t)
    t = re.sub(r'[ \t]+', ' ', t)
    return t.strip()
