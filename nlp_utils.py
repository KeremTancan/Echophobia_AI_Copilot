import re

# Türkçe karakter duyarlı küçük harfe çevirme
def turkish_lower(text):
    if not text:
        return ""
    text = text.replace('İ', 'i').replace('I', 'ı')
    return text.lower()

# Oyun Terimleri ve Doğal Dil Kök Eşleme Kuralları (Stemmer / Normalizer)
STEM_RULES = [
    # Roller ve Karakterler
    (r'^(avcı|avci|canavar|katil|yaratık|yaratik|boss).*', 'avcı'),
    (r'^(hunter).*', 'hunter'),
    (r'^(kaçan|kacan|survivor|kurban|kaçış|kacis).*', 'kaçan'),
    (r'^(runner).*', 'runner'),
    
    # Eylemler & İstatistikler
    (r'^(kurtar|kurtarıl|kurtarma|revive|kaldır|kaldir|yardım|yardim|rez).*', 'kurtar'),
    (r'^(düşür|düsür|düşen|dusen|düştü|dustu|down|nakavt|öl|ölüm|öldür|oldur|seril|indir|biç|bic|avla).*', 'düşür'),
    (r'^(kazan|galip|galibiyet|win|zafer|yendi|yenil|yenme|üstün|ustun|ezdi|ezil|skor|oran).*', 'kazan'),
    (r'^(sür|sure|süre|dakika|dk|zaman|vakit|uzun|kısa|kisa|hızlı|hizli|çabuk|cabuk|dayan).*', 'süre'),
    (r'^(denge|dengesiz|nerf|buff|güçlü|guclu|güçsüz|gucsuz|bozuk|adalet|tavsiye|öneri|oneri|meta|düzelt|duzelt|ayarla|kıs|kis|artır|artir|zayıflat|zayiflat|op).*', 'denge'),
    
    # Oyun Mekanikleri & Tasarım Sohbeti
    (r'^(mekanik|dinamik|oynanış|oynanis).*', 'mekanik'),
    (r'^(sunak|altar|minigame).*', 'sunak'),
    (r'^(ses|eko|ekolokasyon|gürültü|gurultu|adım|adim).*', 'ses'),
    (r'^(pounce|atılma|atilma|saldırı|saldiri).*', 'pounce'),
    (r'^(sis|tuzak|taş|tas|bomba|kalkan|item|eşya|esya|eklenti).*', 'fikir_esya'),
    (r'^(fikir|düşünce|dusunce|akıl|akil|sence).*', 'fikir'),
    (r'^(korku|korkunç|korkunc|gerilim|atmosfer|stres|panik).*', 'atmosfer'),
    (r'^(eğlenceli|eglenceli|zevkli|güzel|guzel|sarar|tutar|potansiyel|başarılı|basarili).*', 'gorus'),
    (r'^(proje|hoca|sunum|rapor|geliştirme|gelistirme|steam).*', 'proje'),
    
    # Haritalar & Lokasyonlar
    (r'^(construction).*', 'construction'),
    (r'^(harita|map|arena|bölge|bolge).*', 'harita'),
]

def normalize_token(word):
    """
    Kelimedeki ekleri soyup temel köke / kavrama indirger.
    """
    w = turkish_lower(word).strip()
    # Harf ve rakam dışı karakterleri temizle
    w = re.sub(r'[^a-zçğıöşü0-9]', '', w)
    if not w:
        return ""
        
    for pattern, stem in STEM_RULES:
        if re.match(pattern, w):
            return stem
    return w

def preprocess_text(text):
    """
    Cümleyi tokenize edip her kelimeyi kök düzeyinde normalize eder.
    """
    clean_text = turkish_lower(text)
    # Noktalama işaretlerini ayıkla
    clean_text = re.sub(r'[^\w\s]', ' ', clean_text)
    words = clean_text.split()
    
    tokens = []
    for w in words:
        norm = normalize_token(w)
        if norm:
            tokens.append(norm)
    return tokens
