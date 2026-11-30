import re

URL_PATTERN = re.compile(r'(https?://|www\.)\S+', re.IGNORECASE)

def extract_features(text: str) -> dict[str, float]:
    url_count = len(URL_PATTERN.findall(text))
    float(url_count)
    letter_char, uppercase_count = 0, 0
    for char in text:
        if char.isalpha():
            letter_char += 1
            if char.isupper():
                uppercase_count += 1
        uppercase_ratio = uppercase_count / letter_char if letter_char else 0.0
    return {
        'uppercase_ratio': uppercase_ratio,
        'url_count': url_count,
    }