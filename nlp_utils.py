import re

# Türkçe karakter duyarlı küçük harfe çevirme
def turkish_lower(text):
    if not text:
        return ""
    text = text.replace('İ', 'i').replace('I', 'ı')
    return text.lower()


# Alan terimlerini koruyarak Türkçe çekim eklerini sadeleştiren normalizer.
# NOT: Slot (Varlık) ayrımını bozmamak için yetenek, eşya, hedef ve metrik
# kavramları kendi özgün köklerine indirgenir (birbirine karıştırılmaz).
STEM_RULES = [
    # 1. Roller (ROLE)
    (r'^(avcı|avci).*', 'avcı'),
    (r'^(canavar).*', 'canavar'),
    (r'^(katil).*', 'katil'),
    (r'^(yaratık|yaratik).*', 'yaratık'),
    (r'^(hunter).*', 'hunter'),
    (r'^(kaçan|kacan).*', 'kaçan'),
    (r'^(runner).*', 'runner'),
    (r'^(survivor).*', 'survivor'),
    (r'^(kurban).*', 'kurban'),

    # 2. Harita (MAP)
    (r'^(construction).*', 'construction'),
    (r'^(şantiye|santiye).*', 'şantiye'),

    # 3. Yetenekler (ABILITY)
    (r'^(pounce).*', 'pounce'),
    (r'^(atılma|atilma).*', 'atılma'),
    (r'^(sonic).*', 'sonic'),
    (r'^(scream).*', 'scream'),
    (r'^(çığlık|ciglik).*', 'çığlık'),
    (r'^(ekolokasyon|echolocation).*', 'ekolokasyon'),
    (r'^(heartbeat).*', 'heartbeat'),
    (r'^(kalp).*', 'kalp'),
    (r'^(atış|atis).*', 'atışı'),
    (r'^(stamina|dayanıklılık|dayaniklilik).*', 'stamina'),

    # 4. Eşyalar (ITEM)
    (r'^(decoy).*', 'decoy'),
    (r'^(batarya|pil).*', 'batarya'),
    (r'^(sis).*', 'sis'),
    (r'^(flaş|flas).*', 'flaş'),
    (r'^(bomba).*', 'bombası'),
    (r'^(tuzak).*', 'tuzak'),
    (r'^(kalkan).*', 'kalkan'),

    # 5. Hedefler (OBJECTIVE)
    (r'^(sunak).*', 'sunak'),
    (r'^(altar).*', 'altar'),
    (r'^(ritüel|rituel).*', 'ritüel'),
    (r'^(minigame).*', 'minigame'),
    (r'^(vinç|vinc).*', 'vinç'),
    (r'^(crane).*', 'crane'),
    (r'^(asansör|asansor).*', 'asansör'),
    (r'^(kapı|kapi).*', 'kapısı'),
    (r'^(gate).*', 'gate'),
    (r'^(çıkış|cikis).*', 'çıkış'),

    # 6. Metrikler & Eylemler (METRIC / ACTION)
    (r'^(kurtar|kurtarıl|kurtarma).*', 'kurtarma'),
    (r'^(revive|rez).*', 'revive'),
    (r'^(düşür|düsür|düşen|dusen|düştü|dustu|düşme|dusme).*', 'düşürülme'),
    (r'^(down|downed).*', 'downed'),
    (r'^(nakavt).*', 'nakavt'),
    (r'^(kazan).*', 'kazanma'),
    (r'^(galibiyet|galip).*', 'galibiyet'),
    (r'^(winrate|win).*', 'winrate'),
    (r'^(süre|sure|sür).*', 'süre'),
    (r'^(dakika|dk).*', 'dakika'),
    (r'^(hotspot).*', 'hotspot'),
    (r'^(ısı|isi).*', 'ısı'),
    (r'^(harita).*', 'harita'),
    (r'^(denge|dengesiz).*', 'denge'),
    (r'^(nerf).*', 'nerf'),
    (r'^(buff).*', 'buff'),
    (r'^(vault|atla|tırman|tirman).*', 'vault'),
]


def clean_words(text):
    """Ham cümleyi Türkçe duyarlı şekilde temizleyip kelime listesi döner (kök kesmeden)."""
    clean_text = turkish_lower(text)
    clean_text = re.sub(r'[^\w\s]', ' ', clean_text)
    words = []
    for w in clean_text.split():
        w = re.sub(r'[^a-zçğıöşü0-9]', '', w)
        if w:
            words.append(w)
    return words


def normalize_token(word):
    """Kelimedeki çekim eklerini alan köküne indirger."""
    w = turkish_lower(word).strip()
    w = re.sub(r'[^a-zçğıöşü0-9]', '', w)
    if not w:
        return ""
    for pattern, stem in STEM_RULES:
        if re.match(pattern, w):
            return stem
    return w


def preprocess_text(text):
    """Cümleyi tokenize edip her kelimeyi alan köküne normalize eder (Bi-LSTM baseline için)."""
    words = clean_words(text)
    return [normalize_token(w) for w in words if normalize_token(w)]
