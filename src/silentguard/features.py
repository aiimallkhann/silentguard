import re

def extract_features(text: str) -> dict[str, float]:
    result = {}
    URL_PATTERN = r'https?://|www\.)\S+'
    url_count = re.findall(pattern=, text, flags=re.IGNORECASE)
    ''' 
    this checks the uppercase letters and returns
    the uppercase letters. and returns ratio between 0.0 and 1.0.
    '''
    letter_char, uppercase_count = 0, 0
    for char in text:
        if char.isalpha():
            letter_char += 1
        if char.isupper():
            uppercase_count += 1
    if letter_char > 0:
        uppercase_ratio = uppercase_count / letter_char
        result['uppercase_ratio'] = uppercase_ratio
        return result
    else:
        uppercase_ratio = 0.0
        result['uppercase_ratio'] = uppercase_ratio
        return result