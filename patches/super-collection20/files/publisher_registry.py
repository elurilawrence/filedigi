"""Requested publication registry. URLs are public reader entry points, not
edition IDs. Edition names, dates, catalogues and page counts are discovered
from publisher UI. Existing slugs/profile paths remain stable.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class Publication:
    name: str
    site: str
    language: str = "te"
    reader: str = ""
    # On a shared publication portal, reject other titles in the catalogue.
    title_scope: str = ""

PUBLICATIONS = {
    "eenadu": Publication("Eenadu", "https://epaper.eenadu.net/"),
    "sakshi": Publication("Sakshi", "https://epaper.sakshi.com/"),
    "andhra-jyothy": Publication("Andhra Jyothy", "https://epaper.andhrajyothy.com/"),
    "andhra-prabha": Publication("Andhra Prabha", "https://epaper.prabhanews.com/"),
    "vaartha": Publication("Vaartha", "https://epaper.vaartha.com/"),
    "prajasakti": Publication("Prajasakti", "https://epaper.prajasakti.com/"),
    "visalaandhra": Publication("Visalaandhra", "https://epaper.visalaandhra.com/"),
    "surya": Publication("Suryaa", "https://www.suryaepaper.com/"),
    "namasthe-telangana": Publication("Namasthe Telangana", "https://epaper.ntnews.com/", reader="https://epaper.ntnews.com/Home/Index"),
    "v6-velugu": Publication("Velugu", "https://epaper.v6velugu.com/"),
    "nava-telangana": Publication("Nava Telangana", "https://epaper.navatelangana.com/"),
    "mana-telangana": Publication("Mana Telangana", "https://epaper.manatelangana.news/"),
    "deccan-chronicle": Publication("Deccan Chronicle", "https://epaper.deccanchronicle.com/states.aspx", "en"),
    "telangana-today": Publication("Telangana Today", "https://epaper.telanganatoday.com/", "en", "https://epaper.ntnews.com/Home/Index"),
    "the-hindu": Publication("The Hindu", "https://epaper.thehindu.com/", "en", "https://epaper.thehindu.com/reader"),
    "disha": Publication("Disha", "https://epaper.dishadaily.com/"),
    "jyothi": Publication("Jyothi", "https://epaper.jyothidaily.com/"),
    "times-of-india": Publication("The Times of India", "https://epaper.indiatimes.com/", "en",
        "https://epaper.indiatimes.com/timesepaper/publication-the-times-of-india,city-delhi.cms", "the times of india"),
    "new-indian-express": Publication("The New Indian Express", "https://epaper.newindianexpress.com/", "en", title_scope="the new indian express"),
    "hans-india": Publication("The Hans India", "https://epaper.thehansindia.com/Home/", "en"),
}
SITES = {key: value.site for key, value in PUBLICATIONS.items()}
ENGLISH = {key for key, value in PUBLICATIONS.items() if value.language == "en"}
BROWSER_ENTRIES = {key: value.reader for key, value in PUBLICATIONS.items() if value.reader}

ALIASES = {
    "suryaa": "surya", "velugu": "v6-velugu", "navatelangana": "nava-telangana",
    "the-times-of-india": "times-of-india", "toi": "times-of-india",
    "the-new-indian-express": "new-indian-express", "tnie": "new-indian-express",
    "the-hans-india": "hans-india",
}

def canonical_publisher(value):
    key = str(value).strip().casefold().replace(" ", "-")
    return ALIASES.get(key, key)

def publisher_language(key):
    # Keep default behavior for existing third-party sidecar consumers.
    pub = PUBLICATIONS.get(canonical_publisher(key))
    return pub.language if pub else "te"

def browser_entry(publisher):
    pub = PUBLICATIONS[publisher]
    return pub.reader or pub.site
