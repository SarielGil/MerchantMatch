import re

def transliterate_hebrew(text):
    """
    Simple transliteration for Hebrew to English.
    Designed for search matching, not perfect pronunciation.
    """
    mapping = {
        'א': 'a', 'ב': 'b', 'ג': 'g', 'ד': 'd', 'ה': 'h', 'ו': 'v', 'ז': 'z',
        'ח': 'ch', 'ט': 't', 'י': 'y', 'כ': 'k', 'ך': 'k', 'ל': 'l', 'מ': 'm',
        'ם': 'm', 'נ': 'n', 'ן': 'n', 'ס': 's', 'ע': 'a', 'פ': 'p', 'ף': 'p',
        'צ': 'ts', 'ץ': 'ts', 'ק': 'k', 'ר': 'r', 'ש': 'sh', 'ת': 't'
    }
    # Remove nikud (vowels)
    text = re.sub(r'[\u0591-\u05C7]', '', text)
    
    # Replace characters
    transliterated = "".join(mapping.get(char, char) for char in text)
    return transliterated

def normalize_text(text):
    if not isinstance(text, str):
        return ""
    # Transliterate if contains Hebrew
    if any('\u0590' <= c <= '\u05FF' for c in text):
        text = transliterate_hebrew(text)
    
    # Remove special characters, lowercase, strip
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return " ".join(text.lower().split())

def normalize_phone(phone):
    if not isinstance(phone, str):
        return ""
    # Keep only digits
    digits = "".join(filter(str.isdigit, phone))
    
    if not digits:
        return ""

    # Standardize length: remove common country codes if they exist
    # Israel (972)
    if digits.startswith("972") and len(digits) > 7:
        digits = digits[3:]
    # USA (1) - Only strip if it results in a 10-digit number
    elif digits.startswith("1") and len(digits) == 11:
        digits = digits[1:]
            
    # Remove leading zero if it exists
    if digits.startswith("0"):
        digits = digits[1:]
        
    return digits
