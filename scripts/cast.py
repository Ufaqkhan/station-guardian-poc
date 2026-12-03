"""The two synthetic characters (v3 strategy). They are invented people: the reference sheets are generated from
these descriptions (make_character.py), never from photos of real people.

LOOK   short description used inside video prompts (what a camera sees from a distance)
SHEET  full-body studio prompt for the reference image used by VACE
"""

LOOK = {
    "man": ("a man in his early thirties with short tousled dark-brown hair and a short dark beard, average athletic "
            "build, wearing a chunky knit crew-neck sweater (mustard yellow with a wide navy-blue band across the "
            "chest), dark-blue straight jeans and brown leather boots"),
    # v4 (professor, 2026-11-04): the man should look white British; same clothes as "man"
    "man2": ("a white British man in his early thirties with fair skin, short neatly cut light-brown hair and a "
             "clean-shaven face, average athletic build, wearing a chunky knit crew-neck sweater (mustard yellow with "
             "a wide navy-blue band across the chest), dark-blue straight jeans and brown leather boots"),
    "woman": ("a slim woman of about twenty-seven with long straight light-brown hair, wearing a pale-blue fluffy knit "
              "sweater, a loose black midi skirt that reaches well below her knees, black opaque tights, black ankle "
              "boots and a small black cross-body bag"),
}

_STUDIO = ("Plain light-grey seamless studio backdrop, even soft daylight, no props, no text. Photorealistic full-length "
           "fashion catalogue photograph, sharp focus, natural skin texture, 50 mm lens at chest height.")

SHEET = {
    "man": ("Full-length photograph of one man standing upright and facing the camera, arms relaxed at his sides, his "
            "whole body visible from the top of his head to his boots with space above and below. He is "
            + LOOK["man"] + ". Calm neutral expression. " + _STUDIO),
    "man2": ("Full-length photograph of one man standing upright and facing the camera, arms relaxed at his sides, "
             "his whole body visible from the top of his head to his boots with space above and below. He is "
             + LOOK["man2"] + ". Calm neutral expression. " + _STUDIO),
    "woman": ("Full-length photograph of one woman standing upright and facing the camera, arms relaxed at her sides, "
              "her whole body visible from the top of her head to her boots with space above and below. She is "
              + LOOK["woman"] + ". Calm neutral expression. " + _STUDIO),
}
