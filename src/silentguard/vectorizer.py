import re
TOKEN_PATTERN = re.compile('[a-z0-9]+', re.IGNORECASE)

def tokenize(text: str) -> list[str]:
    if not text.islower():
        text = text.lower()
    