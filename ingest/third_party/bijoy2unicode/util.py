import re

def doCharMap(text, charMap):
    for srcKey, keyVal in charMap.items():
        text = preg_replace(srcKey, keyVal, text)
    return text

def mb_strlen(str):
    return len(str)

# returns the i-th byte of the multi-byte string str
def mbCharAt(str, i):
    # return mb_substr(str, i, 1)
    # Patched (NAACL demo project, 2026-11-07): mimic JavaScript charAt(), which returns "" out of range;
    # the original raised IndexError at string end and wrapped around for negative indices.
    return str[i] if 0 <= i < len(str) else ''

# returns the javascript 'substring' method equivalent
def subString(string, frm, to):
    # return mb_substr(string, from, to - from)
    return string[frm:to]

def preg_replace(srcKey, keyVal, text):
    #srcKey = "@"+srcKey+"@"
    return re.sub(srcKey, keyVal, text)