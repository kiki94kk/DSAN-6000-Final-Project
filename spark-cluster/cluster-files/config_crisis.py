# code/config_crisis.py
from typing import List

"""
Crisis-related subreddit configuration for:
'How do Reddit users emotionally respond to major crises?'

We define:
- CRISIS_CORE_SUBREDDITS: tightly crisis-related subreddits
- CRISIS_SUBREDDITS_LARGE: core + broader news / economy / regional hubs
"""

# --- Big general news / politics (background, very high volume) ---
BIG_GENERAL_NEWS: List[str] = [
    "news",
    "worldnews",
    "politics",
    "PoliticalDiscussion",
    "NeutralPolitics",
    "Economics",
    "economy",
    "worldpolitics",
    "geopolitics",
    # Optional: very high volume & not always crisis-focused
    # "AskReddit",
    # "changemyview",
    # "technology",
    # "science",
]

# --- Pandemic / public health ---
PANDEMIC_SUBS: List[str] = [
    "Coronavirus",
    "CoronavirusUS",
    "COVID19",
    "COVID19_support",
    "covidlonghaulers",
    "epidemiology",
    "publichealth",
    "medicine",
    "nursing",
    # these are broader but still health-related
    "medical",
    "vaccines",
]

# --- Elections (US) ---
ELECTIONS_US: List[str] = [
    "politics",              # will be de-duplicated later
    "PoliticalDiscussion",
    "NeutralPolitics",
    "Ask_Politics",
    "Conservative",
    "democrats",
    "Republican",
    "Libertarian",
    "Progressive",
    "PoliticalHumor",
    "uspolitics",
]

# --- Elections (international) ---
ELECTIONS_INTL: List[str] = [
    "ukpolitics",
    "CanadianPolitics",
    "australianpolitics",
    "europeanpolitics",
    # Some country subs; these are broader, use with care
    "india",
    # "IndianPolitcs",  # looks like a typo, so we comment it out
    "indiaSpeaks",
    "China",
    "hongkong",
    "taiwan",
    "japan",
    "korea",
    "singapore",
    "malaysia",
    "philippines",
    "indonesia",
    "pakistan",
    "bangladesh",
    "turkey",
    "iran",
    "iraq",
    "israel",
    "palestine",
    "egypt",
    "southafrica",
    "nigeria",
    "kenya",
    "brazil",
    "argentina",
    "mexico",
    "venezuela",
    "chile",
    "spain",
    "france",
    "germany",
    "italy",
    "portugal",
    "greece",
    "netherlands",
    "belgium",
    "switzerland",
    "austria",
    "sweden",
    "norway",
    "denmark",
    "finland",
    "poland",
    "czech",
    "romania",
    "bulgaria",
    "ireland",
]

# --- Conflicts / geopolitics (2023–2024 high activity) ---
CONFLICTS: List[str] = [
    "ukraine",
    "UkraineWarVideoReport",  # be careful with NSFW / graphic content downstream
    "combatnews",
    "IsraelPalestine",
    "Israel",
    "Palestine",
    "Gaza",
    "Syria",
    "Lebanon",
    "Armenia",
    "Azerbaijan",
    "NagornoKarabakh",
    "Sudan",
    "Ethiopia",
    "Yemen",
    "Afghanistan",
    "Myanmar",
    "Russia",
    "China",
    "taiwan",
    "geopolitics",
    "worldpolitics",
]

# --- Disasters / climate / severe weather ---
DISASTERS: List[str] = [
    "earthquakes",
    "volcanoes",
    "severeweather",
    "weather",
    "tornado",
    "hurricanes",
    "Hurricane",
    "wildfire",
    "fire",
    "floods",
    "tsunami",
    "disaster",
    "climate",
    "climatechange",
    "environment",
    # Some specific crisis spikes (use with care)
    "Morocco",
    "Maui",
    "Hawaii",
]

# --- Regional news hubs that spike during crises ---
REGIONAL_NEWS: List[str] = [
    "UnitedKingdom",
    "canada",
    "australia",
    "newzealand",
    "europe",
    "MiddleEastNews",
    "latinamerica",
    "unitedstates",
    # big US cities where local crises / shootings / weather may be discussed
    "nyc",
    "LosAngeles",
    "texas",
    "florida",
    "california",
]

# --- Markets / macro shocks (for economic-crisis angles) ---
ECONOMY_MARKETS: List[str] = [
    "economy",
    "Economics",
    "Macroeconomics",
    "personalfinance",
    "stocks",
    "investing",
    "wallstreetbets",
    "CryptoCurrency",
    "Bitcoin",
    "ethereum",
    "financialnews",
]

# --- Tight crisis-focused list (recommended as a starting point) ---
CRISIS_CORE_SUBREDDITS: List[str] = sorted(set(
    PANDEMIC_SUBS
    + ELECTIONS_US
    + CONFLICTS
    + DISASTERS
))

# --- Final allowlist (wider background version) ---
CRISIS_SUBREDDITS_LARGE: List[str] = sorted(set(
    CRISIS_CORE_SUBREDDITS
    + BIG_GENERAL_NEWS
    + REGIONAL_NEWS
    + ECONOMY_MARKETS
    + ELECTIONS_INTL
))