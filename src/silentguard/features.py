import re
import math

URL_PATTERN = re.compile(r'(?:https?://|www\.)\S+', re.IGNORECASE)

def extract_features(text: str) -> dict[str, float]:
    url_count = len(URL_PATTERN.findall(text))
    url_count = float(url_count)
    letter_char, uppercase_count = 0, 0
    prev_char = None
    current_repeat, max_repeat = 0, 0
    
    char_counts: dict[str, int] = {}
    
    for char in text:
        if char.isalpha():
            letter_char += 1
            if char.isupper():
                uppercase_count += 1
        if char == prev_char:
            current_repeat += 1
        else:
            current_repeat = 1
            prev_char = char
        char_counts[char] = char_counts.get(char, 0) + 1
        max_repeat = max(max_repeat, current_repeat)
    total_chars = len(text)
    char_entropy = 0.0
    if total_chars > 0:
        for count in char_counts.values():
            p = count / total_chars
            char_entropy -= p * math.log2(p)
    uppercase_ratio = uppercase_count / letter_char if letter_char else 0.0
    return {
        'uppercase_ratio': uppercase_ratio,
        'url_count': url_count,
        'max_char_repeat': float(max_repeat),
        'char_entropy': char_entropy
    }