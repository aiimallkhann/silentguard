import re
TOKEN_PATTERN = re.compile(r'[a-z0-9]+')

def tokenize(text: str) -> list[str]:
    text_lower = text.lower()
    tokens = {'free': 0, 'meeting': 1, 'money': 2, 'now': 3}
    if not tokens.__contains__(text):
        new_text = new_text.append(text)
    return TOKEN_PATTERN.findall(text_lower)
