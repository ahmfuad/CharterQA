"""Which field(s) does the citizen ask about?  (AGENTS.md §3.2 `asks_for`)

Transparent keyword rules over normalized text, in Bangla and Banglish/English. Returns fields in priority order;
the answer composer shows the first field prominently and lists the others. Evaluated on dev against the dataset's
intent labels (eval/run_system.py).
"""
import re
import unicodedata

from matcher.normalize import normalize

RULES = [  # (field, patterns) — order matters: more specific intents first. No \b: it fails after Bangla vowel signs.
    ("grievance_route", r"অভিযোগ|আপিল|আপীল|প্রতিকার|সমাধান না|সমাধান দিতে|ব্যর্থ|obhijog|ovijog|abhijog|complain|appeal"),
    ("fee", r"(?<!অ)ফি(?![ঀ-৿])|(?<!অ)ফিস(?!ে)|টাকা|খরচ|মূল্য|মুল্য|চার্জ|পরিশোধ|ভ্যাট|ব্যয়|কত দিতে|কত লাগ|(?<![a-z])fee|taka|(?<![a-z])tk(?![a-z])|khoroch|cost|charge|payment|(?<![a-z])vat(?![a-z])"),
    ("processing_time", r"কত দিন|কতদিন|কত সময়|সময় লাগ|সময়ের মধ্যে|সময়সীমা|কবে|কত ঘণ্টা|কর্মদিবস|koto din|kotodin|koto shomoy|koto somoy|how long|how many days|kobe"),
    ("required_documents", r"ফরম|ফর্ম|(?<![a-z])form(?![a-z])|কাগজ|ডকুমেন্ট|দলিল|কী কী লাগ|কি কি লাগ|সাথে কী|সাথে কি|ছবি|ফটোকপি|কপি দি|সত্যায়িত|সনদ লাগ|আবেদনের সাথে|প্রমাণ|kagoj|document|papers|ki ki lag|chobi|photo|copy"),
    ("service_place", r"কার কাছে (দিতে|দেব|দিব|জমা|পাঠা|আবেদন)|কাকে লিখে|কার বরাবর|বরাবরে|recipient|kar kache (joma|dibo|dite|pathabo)|kar borabor|কোথায়|কোথা থেকে|কোন অফিস|কোথায় যাব|কোথায় পাব|কই পাম|কই যাম|প্রাপ্তিস্থান|ঠিকানা|kothay|kotha theke|kon office|where|address"),
    ("responsible_officer", r"কার সাথে|কার সঙ্গে|কার লগে|লগে কথা|কাকে ধরব|কারে ধরমু|কথা বলব|কথা কইমু|কার কাছে|কর্মকর্তা|যোগাযোগ|ফোন|মোবাইল|ইমেইল|নম্বর|kar sathe|kar shathe|kake dhorbo|kotha bolbo|kar kache|officer|contact|phone|number|jogajog"),
    ("procedure", r"কিভাবে|কীভাবে|কেমনে|কি করব|কী করব|কী কী করতে|কি কি করতে|পদ্ধতি|প্রক্রিয়া|নিয়ম|ধাপ|পৌঁছায়|kivabe|kibhabe|kemne|ki korbo|ki ki korte|how to|how do|process|procedure|niyom|submit"),
    ("eligibility", r"যোগ্যতা|কারা পাবে|কে পাবে|শর্ত|বয়স কত|jogyota|eligib|who can"),
]


def _prep(p):
    # make literal patterns match normalize(): NFC + single code point for ya-with-nukta
    return unicodedata.normalize("NFC", p).replace("\u09af\u09bc", "\u09df")


COMPILED = [(f, re.compile(_prep(p))) for f, p in RULES]


def detect(text: str) -> list:
    t = normalize(text)
    fields = [f for f, rx in COMPILED if rx.search(t)]
    return fields or ["overview"]
