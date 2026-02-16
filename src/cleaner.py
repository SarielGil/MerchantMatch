# Helper for text cleaning and transliteration
def normalize_text(text):
    # TODO: Implement transliteration from Hebrew to English
    return text.strip().lower()

def normalize_phone(phone):
    # TODO: Implement phone number normalization
    return "".join(filter(str.isdigit, phone))
