MOODS = {
    "calm": ["calm", "relax", "peaceful", "soothing", "mellow"],
    "chill": ["chill", "laid back", "laid-back"],
    "focus": ["focus", "concentrat", "deep work", "study", "studying", "coding"],
    "energetic": ["energetic", "energy", "hype", "pump", "intense", "high energy"],
    "happy": ["happy", "cheerful", "feel good", "feel-good", "joy"],
    "sad": ["sad", "melanchol", "heartbreak", "rainy", "cry"],
    "romantic": ["romantic", "love", "date night"],
    "dark": ["dark", "moody", "brooding"],
    "uplifting": ["uplifting", "motivat", "positive"],
    "nostalgic": ["nostalg", "throwback", "retro"],
}
ACTIVITIES = {
    "study": ["study", "studying", "focus", "deep work", "working", "coding", "reading"],
    "workout": ["workout", "gym", "lifting", "training"],
    "run": ["running", " run ", "jog"],
    "sleep": ["sleep", "bedtime", "insomnia"],
    "party": ["party", "dance", "celebrat"],
    "drive": ["drive", "driving", "road trip", "commute"],
    "cooking": ["cooking", "dinner", "kitchen"],
}
GENRES = {
    "lofi": ["lofi", "lo-fi"], "jazz": ["jazz"], "rock": ["rock"], "pop": ["pop"],
    "hiphop": ["hip hop", "hip-hop", "hiphop", "rap"], "electronic": ["electronic", "edm", "techno", "house"],
    "classical": ["classical", "orchestra", "piano"], "ambient": ["ambient"], "indie": ["indie"],
    "folk": ["folk", "acoustic"], "bollywood": ["bollywood", "hindi film"], "metal": ["metal"],
}
LANGS = {"hi": ["hindi"], "en": ["english"], "bn": ["bengali", "bangla"], "es": ["spanish"], "ko": ["korean", "k-pop", "kpop"]}
CONFLICTS = [({"calm", "chill"}, {"energetic"}), ({"sleep"}, {"workout", "party", "run"})]
