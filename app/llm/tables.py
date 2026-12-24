"""Static lookup tables for audio/emphasis planning.

These are plain data tables shared by production planning code.
"""

EMPHASIS_KINDS = {
    "boom": "boom", "explosion": "boom", "explode": "boom", "crash": "boom", "impact": "boom",
    "thunder": "boom", "blast": "boom", "collision": "boom",
    "whoosh": "whoosh", "swoosh": "whoosh", "zoom": "whoosh", "fly": "whoosh",
    "ding": "ding", "chime": "ding", "bell": "ding", "notification": "ding",
    "rise": "riser", "rises": "riser", "climax": "riser", "launch": "riser",
    "pulse": "pulse", "heartbeat": "pulse", "beat": "pulse",
}

STYLE_LANGUAGE = {
    "cinematic": {"mood": "epic and atmospheric", "shot_types": ["wide establishing", "slow push-in", "aerial", "dramatic close-up"], "pacing": "slow and deliberate", "palette": ["deep teal", "amber", "charcoal"]},
    "documentary": {"mood": "grounded and factual", "shot_types": ["handheld realism", "interview close-up", "archival wide"], "pacing": "steady", "palette": ["neutral grey", "warm sand", "muted blue"]},
    "tech": {"mood": "futuristic and precise", "shot_types": ["macro detail", "clean product shots", "motion graphics"], "pacing": "brisk", "palette": ["electric blue", "violet", "near-black"]},
    "nature": {"mood": "serene and vivid", "shot_types": ["aerial landscape", "macro flora", "slow pan"], "pacing": "calm", "palette": ["forest green", "sky blue", "sunlit gold"]},
    "vlog": {"mood": "energetic and personal", "shot_types": ["dynamic POV", "quick cuts", "candid"], "pacing": "fast", "palette": ["vivid coral", "sunny yellow", "aqua"]},
    "moody": {"mood": "dark and introspective", "shot_types": ["low-key close-up", "silhouette", "slow dolly"], "pacing": "very slow", "palette": ["midnight blue", "smoke grey", "deep red"]},
    "horror": {"mood": "dread-filled and unsettling", "shot_types": ["slow push-in", "low-key close-up", "shadow detail", "locked-off static wide", "negative space"], "pacing": "long quiet stretches punctuated by sudden beats", "palette": ["near-black", "cold blue", "sickly green", "blood red"]},
    "motivation": {"mood": "uplifting and driving", "shot_types": ["rising wide", "determined close-up", "sunrise aerial", "dynamic tracking shot"], "pacing": "building steadily to a climax", "palette": ["warm gold", "deep blue", "bright white"]},
}

MOOD_MUSIC = {
    "epic": "epic", "dramatic": "epic", "calm": "calm", "serene": "calm",
    "energetic": "upbeat", "fast": "upbeat", "mysterious": "mysterious",
    "dark": "mysterious", "warm": "warm", "factual": "calm", "futuristic": "mysterious",
}

AMBIENCE_BY_KEYWORD = {
    "ocean": "ocean", "sea": "ocean", "waves": "ocean", "beach": "ocean",
    "forest": "forest", "jungle": "forest", "trees": "forest", "woods": "forest",
    "city": "city", "urban": "city", "street": "city", "traffic": "city",
    "rain": "rain", "storm": "storm", "wind": "wind", "desert": "desert",
    "space": "space", "night": "night", "market": "crowd",
}
