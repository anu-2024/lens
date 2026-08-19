def translate_text(text,target):
    if not text.strip() or target=="English": return text.strip()
    codes={"Hindi":"hi","Kannada":"kn","Tamil":"ta","Telugu":"te","Malayalam":"ml","French":"fr","Spanish":"es"}
    try:
        from deep_translator import GoogleTranslator
        return GoogleTranslator(source="auto",target=codes[target]).translate(text[:4000])
    except Exception: return ""
