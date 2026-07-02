"""
Wisdom AI -- Theme Engine
==========================
When given a theme keyword, this engine enriches the image generation prompt
with authentic visual elements, colors, textures, landmarks, and atmosphere.

Examples:
  "hackathon poster, Rajasthan theme" ->
    adds: Hawa Mahal architecture, desert landscape, jaali patterns, saffron/
    orange/gold palette, camel silhouettes, traditional arches, sand dunes

  "birthday invitation, underwater theme" ->
    adds: coral reef, bioluminescent creatures, deep blue, caustic light
    patterns, bubbles, tropical fish

  "tech startup poster, cyberpunk theme" ->
    adds: neon-lit rain-soaked streets, holographic displays, dark city
    skyline, purple/cyan accent lights, circuit patterns

The engine:
1. Detects themes from user prompt (keywords, context)
2. Looks up theme vocabulary (elements, colors, mood, composition)
3. Injects enrichment into the positive prompt
4. Optionally blends multiple themes
5. Works for ALL design types: posters, logos, banners, photos, art

No API call needed -- pure local knowledge base.
"""

from __future__ import annotations
import re
from typing import Optional


# ---------------------------------------------------------------------------
# Theme vocabulary database
# Each entry: elements, colors, mood, composition, textures, avoid
# ---------------------------------------------------------------------------

THEMES = {

    # ── Indian / Regional Cultural ─────────────────────────────────────────
    "rajasthan": {
        "elements": [
            "Hawa Mahal palace facade", "intricate jaali lattice work",
            "sand dunes under golden light", "camel silhouettes at sunset",
            "traditional Rajput arches and domes", "marigold garlands",
            "blue city Jodhpur rooftops", "desert fort battlements",
            "colorful Bandhani textile patterns", "peacock motifs",
            "terracotta pottery", "mehendi henna patterns",
            "jharokha ornate window frames", "stepwell geometry",
        ],
        "colors":   ["saffron orange", "desert gold", "royal maroon",
                     "peacock teal", "sandstone beige", "deep indigo", "ivory white"],
        "mood":     "majestic, warm, heritage, regal, golden hour glow",
        "composition": "symmetrical palace architecture, vast desert horizon, warm backlighting",
        "textures": ["carved sandstone", "textured cloth", "ancient weathered stone"],
        "landmarks": ["Hawa Mahal", "Amber Fort", "Mehrangarh Fort", "City Palace",
                      "Thar Desert", "Pushkar Lake", "Jaipur Pink City"],
    },

    "india": {
        "elements": [
            "lotus flower", "peacock national bird", "Ashoka chakra",
            "taj mahal silhouette", "temple gopuram tower", "rangoli patterns",
            "diya oil lamps", "turmeric and saffron colors",
            "ancient banyan tree", "traditional kolam", "tricolor motifs",
        ],
        "colors":   ["saffron", "India green", "navy blue", "white", "gold"],
        "mood":     "vibrant, cultural, diverse, warm, celebratory",
        "composition": "layered cultural richness, warm festive light",
        "textures": ["silk fabric texture", "clay pottery", "carved wood"],
    },

    "japan": {
        "elements": [
            "cherry blossom sakura", "Mount Fuji silhouette",
            "red torii gate", "bamboo forest", "koi fish pond",
            "zen garden raked gravel", "paper lanterns", "origami crane",
            "rising sun rays", "samurai armor motif", "pagoda temple",
            "wisteria hanging flowers",
        ],
        "colors":   ["cherry blossom pink", "deep red", "white", "gold", "ink black", "jade green"],
        "mood":     "serene, balanced, minimalist, timeless, poetic",
        "composition": "negative space, asymmetric balance, layered depth",
        "textures": ["rice paper", "wooden grain", "smooth stone"],
    },

    "medieval": {
        "elements": [
            "stone castle battlements", "heraldic shield and crest",
            "armored knight", "dragon silhouette", "torch flames",
            "wooden drawbridge", "iron chains", "old parchment map",
            "crossed swords", "stained glass window patterns",
            "stone dungeon walls", "wax seal",
        ],
        "colors":   ["blood red", "midnight black", "burnished gold",
                     "forest green", "steel grey", "royal purple"],
        "mood":     "dark, epic, powerful, mystical, dramatic",
        "composition": "dramatic low angle, moody lighting, high contrast",
        "textures": ["rough stone", "aged leather", "weathered metal"],
    },

    "viking": {
        "elements": [
            "longship on stormy sea", "Norse rune carvings",
            "Mjolnir hammer", "northern lights aurora",
            "Viking warrior with horned helm", "wolf and raven",
            "knotwork patterns", "wooden great hall",
            "shield wall formation", "snow-capped mountains",
        ],
        "colors":   ["ice blue", "steel grey", "forest green",
                     "blood red", "black", "bone white"],
        "mood":     "fierce, epic, cold, powerful, mythic",
        "composition": "wide landscape, dramatic sky, strong silhouettes",
    },

    # ── Nature / Environment ───────────────────────────────────────────────
    "ocean": {
        "elements": [
            "deep blue ocean waves", "coral reef ecosystem",
            "bioluminescent sea creatures", "underwater light caustics",
            "tropical fish school", "sea turtle", "kelp forest",
            "ocean surface seen from below", "lighthouse on rocky cliff",
            "breaking waves on shore", "moonlit sea reflection",
        ],
        "colors":   ["deep ocean blue", "aquamarine", "seafoam green",
                     "coral pink", "pearl white", "navy", "turquoise"],
        "mood":     "vast, mysterious, peaceful, powerful, immersive",
        "composition": "underwater perspective, light rays through water, horizon line",
        "textures": ["water surface ripples", "sandy seafloor", "coral texture"],
    },

    "forest": {
        "elements": [
            "ancient towering trees", "sun rays filtering through canopy",
            "moss-covered rocks", "forest floor ferns",
            "misty morning fog", "fireflies at dusk",
            "owl on gnarled branch", "mushroom fairy ring",
            "hidden forest path", "babbling brook",
        ],
        "colors":   ["deep forest green", "earthy brown", "golden sunlight",
                     "moss green", "bark grey", "violet shadow"],
        "mood":     "mystical, peaceful, ancient, magical, alive",
        "composition": "vertical towering trees, dappled light, depth through fog",
        "textures": ["rough bark", "soft moss", "leaf litter"],
    },

    "space": {
        "elements": [
            "vast star field nebula", "glowing galaxy spiral",
            "distant planet with rings", "astronaut floating free",
            "space station silhouette", "comet streaking past",
            "black hole with accretion disk", "lunar surface",
            "aurora-like nebula clouds", "solar flare",
        ],
        "colors":   ["deep space black", "nebula purple", "electric blue",
                     "stardust white", "cosmic pink", "galaxy teal"],
        "mood":     "infinite, awe-inspiring, mysterious, epic, futuristic",
        "composition": "vast scale contrast, dramatic scale, dark with vivid light",
        "textures": ["star field", "gas cloud wisps", "metallic spacecraft"],
    },

    "desert": {
        "elements": [
            "endless sand dunes", "desert sunset orange sky",
            "lone cactus silhouette", "heat shimmer mirage",
            "cracked dry earth", "scorpion shadow",
            "ancient ruin half-buried in sand",
            "caravan of camels at sunset",
        ],
        "colors":   ["burnt orange", "sand gold", "terracotta", "sky blue",
                     "bleached white", "deep shadow purple"],
        "mood":     "vast, lonely, harsh, beautiful, timeless",
        "composition": "sweeping dunes, big sky, strong shadows",
    },

    "mountains": {
        "elements": [
            "snow-capped mountain peaks", "alpine meadow wildflowers",
            "glacial lake reflection", "mountain mist and clouds",
            "rocky cliff face", "pine forest on slopes",
            "narrow mountain path", "sunrise alpenglow",
        ],
        "colors":   ["ice white", "granite grey", "alpine green",
                     "crystal blue", "sunset pink", "deep shadow blue"],
        "mood":     "majestic, pristine, powerful, serene, expansive",
        "composition": "vertical scale, panoramic wide shot, leading lines upward",
    },

    "underwater": {
        "elements": [
            "crystal clear underwater world", "coral garden",
            "rays of light from surface", "schools of neon fish",
            "giant manta ray", "seahorse on coral",
            "shipwreck covered in barnacles", "jellyfish medusa swarm",
        ],
        "colors":   ["turquoise", "deep blue", "bioluminescent green",
                     "coral orange", "pearl white", "deep navy"],
        "mood":     "surreal, peaceful, mysterious, otherworldly",
    },

    # ── Style / Aesthetic ──────────────────────────────────────────────────
    "cyberpunk": {
        "elements": [
            "neon-lit rain-soaked streets", "towering megacity skyline",
            "holographic advertisements", "augmented reality overlays",
            "dark alleyway with neon reflections", "flying vehicles",
            "cybernetic implants", "glowing circuit patterns",
            "dystopian urban sprawl", "hacker with tech glasses",
        ],
        "colors":   ["neon cyan", "electric purple", "hot pink",
                     "acid yellow", "pitch black", "chrome silver"],
        "mood":     "gritty, futuristic, dark, electric, urban dystopia",
        "composition": "low camera angle, rain reflections, vertical city",
        "textures": ["wet asphalt", "glowing neon", "metal grating"],
    },

    "steampunk": {
        "elements": [
            "brass cogwheels and gears", "Victorian airship",
            "steam vents and pipes", "clockwork mechanism",
            "antique leather goggles", "copper riveted machinery",
            "gas lamp street lighting", "Victorian iron bridge",
        ],
        "colors":   ["brass gold", "copper brown", "dark mahogany",
                     "steam white", "gun-metal grey", "forest green"],
        "mood":     "retro-futuristic, mechanical, romantic, industrial",
        "composition": "intricate detail, depth of mechanical complexity",
        "textures": ["polished brass", "worn leather", "riveted metal"],
    },

    "retro": {
        "elements": [
            "vintage halftone dot pattern", "retro color palette",
            "old school typography", "vintage poster aesthetic",
            "80s grid and sunset", "VHS grain texture",
            "neon signs on dark background", "classic car silhouette",
        ],
        "colors":   ["sunset orange", "retro purple", "pastel pink",
                     "seafoam green", "cream yellow", "sky blue"],
        "mood":     "nostalgic, warm, fun, vibrant, timeless",
        "textures": ["paper grain", "halftone dots", "VHS noise"],
    },

    "minimalist": {
        "elements": [
            "single clean geometric shape", "generous white space",
            "one strong focal element", "clean grid alignment",
            "subtle shadow for depth", "thin elegant lines",
        ],
        "colors":   ["white", "light grey", "black", "one accent color"],
        "mood":     "clean, sophisticated, modern, calm, precise",
        "composition": "centered subject, lots of breathing space, rule of thirds",
        "textures": ["smooth matte", "subtle paper texture"],
    },

    "futuristic": {
        "elements": [
            "sleek glass and steel architecture", "holographic displays",
            "clean white surfaces with blue light accents",
            "AI humanoid robot", "quantum computer visualization",
            "DNA helix glowing blue", "neural network pattern",
            "smart city aerial view",
        ],
        "colors":   ["white", "electric blue", "cyan", "silver",
                     "black", "soft violet"],
        "mood":     "clean, advanced, optimistic, bright, technological",
        "composition": "clean lines, geometric precision, dramatic lighting",
    },

    "vintage": {
        "elements": [
            "aged sepia tones", "vintage paper texture",
            "old postage stamp border", "classic serif typography",
            "antique compass or map", "worn edges and foxing",
            "vintage botanical illustration", "old photograph look",
        ],
        "colors":   ["sepia brown", "faded cream", "muted green",
                     "dusty rose", "aged gold", "antique white"],
        "mood":     "nostalgic, timeless, authentic, worn, classic",
        "textures": ["aged paper", "yellowed print", "foxing spots"],
    },

    # ── Event / Purpose ────────────────────────────────────────────────────
    "hackathon": {
        "elements": [
            "glowing code on dark screen", "laptop with Matrix code",
            "network nodes connecting", "binary data streams",
            "circuit board patterns", "keyboard closeup",
            "developer team collaboration", "light bulb idea moment",
            "trophy or medal for winner", "24 hour clock",
        ],
        "colors":   ["dark background", "electric green", "neon blue",
                     "white text", "accent orange", "circuit gold"],
        "mood":     "energetic, technical, competitive, innovative, dynamic",
        "composition": "dark background with glowing elements, tech energy",
    },

    "wedding": {
        "elements": [
            "romantic floral arrangement roses", "wedding rings intertwined",
            "flowing white fabric", "candlelight ambiance",
            "elegant gold calligraphy", "dove silhouettes",
            "soft bokeh background", "floral arch gateway",
        ],
        "colors":   ["pure white", "blush pink", "champagne gold",
                     "sage green", "ivory cream", "dusty rose"],
        "mood":     "romantic, elegant, soft, joyful, timeless",
        "composition": "soft focus, centered symmetry, warm light",
        "textures": ["silk fabric", "petal softness", "gold foil"],
    },

    "festival": {
        "elements": [
            "colorful fireworks burst", "festive lanterns floating",
            "celebration confetti", "joyful crowd in color",
            "decorative string lights", "festive food and sweets",
            "dancers in traditional costumes",
        ],
        "colors":   ["vivid red", "bright yellow", "electric blue",
                     "hot pink", "deep orange", "white sparkle"],
        "mood":     "joyful, celebratory, vibrant, energetic, festive",
        "composition": "dynamic motion, explosions of color, energy",
    },

    "sports": {
        "elements": [
            "dynamic athlete in action", "stadium crowd roar",
            "speed motion blur", "spotlight on player",
            "victory podium", "trophy glinting",
            "team colors in motion",
        ],
        "colors":   ["bold team colors", "black", "white", "gold"],
        "mood":     "powerful, dynamic, competitive, victorious, energetic",
        "composition": "low angle action shot, dramatic lighting, motion blur",
    },

    "music": {
        "elements": [
            "musical notes floating", "concert stage lights",
            "speaker waveform visualization", "vinyl record",
            "electric guitar silhouette", "microphone spotlight",
            "crowd with raised hands",
        ],
        "colors":   ["black", "spotlight white", "electric blue",
                     "neon purple", "golden yellow"],
        "mood":     "electric, passionate, rhythmic, powerful, expressive",
    },

    "food": {
        "elements": [
            "fresh ingredients artfully arranged", "steam rising from dish",
            "rich textures and colors", "close up food photography",
            "rustic wooden background", "herbs and spices scattered",
            "golden hour food styling",
        ],
        "colors":   ["warm golden", "rich red", "fresh green",
                     "cream white", "earthy brown"],
        "mood":     "appetizing, warm, inviting, fresh, delicious",
        "composition": "flat lay or 45-degree angle, hero lighting",
    },

    "education": {
        "elements": [
            "open books with glowing pages", "graduation mortarboard",
            "lightbulb idea moment", "pencil and notebook",
            "chalkboard with formulas", "globe of the world",
            "learning tree growing from book",
        ],
        "colors":   ["academic blue", "warm gold", "white",
                     "forest green", "bright orange"],
        "mood":     "inspiring, clear, professional, motivating, bright",
    },

    "technology": {
        "elements": [
            "neural network visualization", "binary code streams",
            "circuit board macro", "AI brain glowing",
            "connected world map", "smartphone hologram",
            "cloud computing data center",
        ],
        "colors":   ["electric blue", "white", "dark navy",
                     "neon green", "silver", "deep black"],
        "mood":     "innovative, clean, precise, forward-looking",
    },
}

# Aliases -- common alternate names that map to theme keys
THEME_ALIASES = {
    "rajasthani": "rajasthan", "jaipur": "rajasthan", "jodhpur": "rajasthan",
    "thar": "rajasthan", "pink city": "rajasthan",
    "japanese": "japan", "sakura": "japan", "anime setting": "japan",
    "sea": "ocean", "beach": "ocean", "marine": "ocean",
    "woods": "forest", "jungle": "forest", "trees": "forest",
    "outer space": "space", "galaxy": "space", "cosmic": "space",
    "sandy": "desert", "sahara": "desert", "arid": "desert",
    "alpine": "mountains", "himalaya": "mountains", "himalayan": "mountains",
    "cyber": "cyberpunk", "neo-noir": "cyberpunk",
    "steam": "steampunk", "victorian": "steampunk",
    "80s": "retro", "90s": "retro", "vintage style": "retro",
    "modern": "futuristic", "sci-fi": "futuristic", "scifi": "futuristic",
    "coding": "hackathon", "programming": "hackathon", "developer": "hackathon",
    "marriage": "wedding", "shaadi": "wedding", "vivah": "wedding",
    "celebration": "festival", "diwali": "festival", "holi": "festival",
    "athletic": "sports", "cricket": "sports", "football": "sports",
    "concert": "music", "band": "music", "dj": "music",
    "restaurant": "food", "cuisine": "food", "recipe": "food",
    "school": "education", "college": "education", "university": "education",
    "tech": "technology", "ai": "technology", "digital": "technology",
}


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def detect_themes(text: str) -> list[str]:
    """Extract all theme keywords from a prompt. Returns list of theme keys."""
    t       = text.lower()
    found   = []
    # Direct theme key match
    for key in THEMES:
        if key in t:
            found.append(key)
    # Alias match
    for alias, key in THEME_ALIASES.items():
        if alias in t and key not in found:
            found.append(key)
    # Remove duplicates, preserve order
    seen = set()
    result = []
    for k in found:
        if k not in seen:
            seen.add(k)
            result.append(k)
    return result


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------

def enrich_prompt(
    user_prompt:   str,
    extra_themes:  list[str] = None,
    max_elements:  int       = 5,
    blend:         bool      = True,
) -> dict:
    """
    Enrich a prompt with theme vocabulary.

    Args:
        user_prompt:  Original prompt
        extra_themes: Force-add specific themes even if not in prompt
        max_elements: Max visual elements to add per theme (avoids overloading)
        blend:        If multiple themes found, blend them intelligently

    Returns:
        {
          "enriched_prompt": str,  -- full enhanced prompt with theme elements
          "themes_found":   list,  -- detected themes
          "colors":         str,   -- suggested color palette
          "mood":           str,   -- mood/atmosphere
          "composition":    str,   -- composition guidance
          "landmarks":      list,  -- specific landmarks to include (if any)
        }
    """
    themes_detected = detect_themes(user_prompt)
    all_themes      = list(dict.fromkeys(themes_detected + (extra_themes or [])))

    if not all_themes:
        return {
            "enriched_prompt": user_prompt,
            "themes_found":    [],
            "colors":          "",
            "mood":            "",
            "composition":     "",
            "landmarks":       [],
        }

    # Gather vocabulary from all matched themes
    all_elements    = []
    all_colors      = []
    all_moods       = []
    all_compositions= []
    all_landmarks   = []
    all_textures    = []

    for theme_key in all_themes[:3]:   # max 3 themes blended
        t = THEMES.get(theme_key, {})
        elems = t.get("elements", [])
        import random
        # Pick diverse elements (not too many)
        chosen = random.sample(elems, min(max_elements, len(elems))) if elems else []
        all_elements.extend(chosen)
        all_colors.extend(t.get("colors", [])[:4])
        if t.get("mood"):
            all_moods.append(t["mood"])
        if t.get("composition"):
            all_compositions.append(t["composition"])
        all_landmarks.extend(t.get("landmarks", []))
        all_textures.extend(t.get("textures", [])[:2])

    # Build enrichment string
    elem_str    = ", ".join(all_elements[:8])
    color_str   = ", ".join(list(dict.fromkeys(all_colors))[:6])
    mood_str    = " | ".join(list(dict.fromkeys(all_moods)))
    comp_str    = " | ".join(list(dict.fromkeys(all_compositions)))
    texture_str = ", ".join(list(dict.fromkeys(all_textures))[:4])

    # Compose the full enriched prompt
    parts = [user_prompt.rstrip(",. ")]
    if elem_str:
        parts.append(f"featuring {elem_str}")
    if color_str:
        parts.append(f"color palette: {color_str}")
    if mood_str:
        parts.append(f"atmosphere: {mood_str}")
    if texture_str:
        parts.append(f"textures: {texture_str}")
    if comp_str:
        parts.append(f"composition: {comp_str}")

    enriched = ", ".join(parts)

    return {
        "enriched_prompt": enriched,
        "themes_found":    all_themes,
        "colors":          color_str,
        "mood":            mood_str,
        "composition":     comp_str,
        "landmarks":       all_landmarks,
        "elements_added":  all_elements,
    }


# ---------------------------------------------------------------------------
# Quick helper for prompt builders
# ---------------------------------------------------------------------------

def get_theme_colors(themes: list[str]) -> str:
    """Get combined color palette string for given themes."""
    colors = []
    for t in themes:
        colors.extend(THEMES.get(t, {}).get("colors", [])[:3])
    return ", ".join(list(dict.fromkeys(colors))[:6])


def get_theme_mood(themes: list[str]) -> str:
    """Get combined mood string."""
    moods = [THEMES.get(t, {}).get("mood", "") for t in themes]
    return " | ".join(m for m in moods if m)


def list_themes() -> list[str]:
    """All available theme names."""
    return sorted(THEMES.keys())


def describe_theme(theme_key: str) -> dict:
    """Return full theme data for a given key."""
    t = THEMES.get(theme_key, {})
    return {
        "key":        theme_key,
        "elements":   t.get("elements", []),
        "colors":     t.get("colors", []),
        "mood":       t.get("mood", ""),
        "composition":t.get("composition", ""),
        "landmarks":  t.get("landmarks", []),
        "textures":   t.get("textures", []),
    }
