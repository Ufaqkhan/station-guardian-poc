"""PAN 2 (IFM/MBZUAI, 29B world model) comparison prompts: three image-to-video tests from v5 r3 frames, same
moments as the Cosmos comparison (walk-in 9 s, bench 40.5 s) plus the whole grab sequence (54 s, 10 s).

PAN 2 is conditioned on structured world-state captions (7-key JSON, policy: work/pan2/docs/system_prompt.md). The
positives below were authored by hand from the viewed start frames (work/pan2/in/*_start.png); the fixed negative is
attached by PAN 2's own helper (docs/scripts/prompt_tools.py assemble), never edited.

  python scripts/pan2_prompts.py            # -> work/pan2/in/request.json + positive.json
  python3 work/pan2/docs/scripts/prompt_tools.py assemble --request ... --positive ... --output ...
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from sg_paths import ROOT  # noqa: E402  data folder: SG_ROOT (config/env.sh), default this repository
D = os.path.join(ROOT, "work", "pan2", "in")

STYLE = ("Photorealistic fixed CCTV security camera footage of a real UK railway platform, natural colour, one "
         "uninterrupted continuous static shot.")
LIGHT = ("Bright afternoon sun from behind the camera on the left casts hard diagonal shadows of the black railings "
         "and benches across the grey asphalt; people are sunlit with crisp shadows at their feet.")
VIEW = ("High fixed camera above the platform looking steeply down and along it: track and white platform edge on "
        "the left, buff tactile paving and a bright yellow safety line through the middle, a black metal railing with "
        "dark slatted benches with purple armrests on the right, a yellow grit bin at the bottom right. People appear "
        "full-length and small to medium in frame.")
WOMAN = ("Young adult woman, slim, long straight light-brown hair, pale-blue fluffy knit sweater, loose black midi "
         "skirt, black opaque tights, black ankle boots, small black cross-body bag on a thin strap at her hip.")
MAN = ("White British man in his early thirties, fair skin, short neat light-brown hair, clean-shaven, chunky "
       "mustard-yellow knit crew-neck sweater with one wide navy band across the chest, dark-blue straight jeans, "
       "brown leather boots.")
QUALITY = {"video_quality": "Sharp, steady security-camera clarity with stable faces, hands and clothing.",
           "text_logos_overlays": "Painted white 'Mind the Gap' lettering on the platform surface stays fixed.",
           "artifacts": None}


def subj(*people):
    names = {"woman": ("Woman in pale-blue sweater", WOMAN), "man": ("Man in mustard-yellow sweater", MAN)}
    return [{"subject_id": f"<|Subject{i + 1}|>", "display_name": names[p][0], "subject_attribute": names[p][1]}
            for i, p in enumerate(people)]


def ev(i, t, text, actions):
    return {"event_index": i, "time_range_sec": t, "event_description": text,
            "camera_motion": [{"time_range_sec": t, "camera_motion": ["static"]}],
            "contained_actions": [{"time_range_sec": a, "action": b} for a, b in actions]}


def caption(init, subjects, events):
    return {"video_style": STYLE, "lighting": LIGHT, "perspective_view": VIEW, "subjects_lifecycle": subjects,
            "init_frame_visual_description": init, "events": events, "quality": QUALITY}


W, M = "<|Subject1|>", "<|Subject2|>"
CLIPS = []

# 1. walk-in (v5 T144 = 9.0 s): he enters from the top and walks down towards her bench
CLIPS.append(dict(
    name="walkin", t=144, duration=5.0,
    original=("CCTV of a station platform: a woman sits alone on a bench looking at her phone; a man walks down the "
              "platform towards the camera and towards her bench."),
    cap=caption(
        "The woman sits alone on the nearer bench on the right, half-way down the frame, leaning over her phone held "
        "in both hands on her lap, legs crossed, bag on the seat beside her. At the very top of the frame only the "
        "jeans and brown boots of a man are visible, mid-stride on the walkway between the yellow line and the "
        "benches, walking towards the camera. The rest of the long platform is empty.",
        subj("woman", "man"),
        [ev(0, "0 to 2.5", "The man walks steadily down the walkway towards the camera, his whole body coming into "
            "view from the top edge, arms swinging loosely, heading for the bench where the woman sits. She keeps "
            "looking down at her phone.",
            [("0 to 2.5", M + " walks down the platform towards the camera"),
             ("0 to 2.5", W + " sits on the bench looking at her phone")]),
         ev(1, "2.5 to 5", "He keeps walking until he is a few steps from her bench, slowing slightly and glancing "
            "at her. She stays seated, head down, thumb moving on her phone.",
            [("2.5 to 5", M + " walks on and slows near the bench, looking at " + W),
             ("2.5 to 5", W + " stays seated, scrolling her phone")])])))

# 2. bench (v5 T648 = 40.5 s): seated, he leans right in, she leans away
CLIPS.append(dict(
    name="bench", t=648, duration=5.0,
    original=("The man sits uncomfortably close to the woman on the bench and leans right in towards her; she leans "
              "away from him and turns her shoulder to him, holding her phone close."),
    cap=caption(
        "On the nearer bench on the right the man sits on the end seat nearest the camera and the woman on the next "
        "seat along, so close that his shoulder is just in front of hers. Both face the walkway. She looks down at "
        "the phone in her hands; he is turned towards her, hunched, forearms on his knees.",
        subj("woman", "man"),
        [ev(0, "0 to 2.5", "He leans further in towards her, his shoulder almost against hers, head turned to talk "
            "at her. She leans away towards the far armrest and turns her shoulder to him, holding her phone close "
            "to her chest.",
            [("0 to 2.5", M + " leans in towards " + W + " and talks at her"),
             ("0.5 to 2.5", W + " leans away and turns her shoulder to " + M)]),
         ev(1, "2.5 to 5", "He stays pressed close, still hunched towards her. She sits rigid at the far end of "
            "her seat, eyes fixed on her phone, keeping her body turned away from him.",
            [("2.5 to 5", M + " stays hunched close to " + W),
             ("2.5 to 5", W + " sits rigid, turned away, looking at her phone")])])))

# 3. grab (v5 T864 = 54.0 s): the whole grab sequence in one 10 s simulation
CLIPS.append(dict(
    name="grab", t=864, duration=10.0,
    original=("The woman walks away from the man along the platform; he catches up and grabs her upper arm from "
              "behind; she tries to push his hand off while he pulls her back and leans in; she wrenches free and "
              "shoves him in the chest with both hands; he stumbles back towards the bench and she backs away."),
    cap=caption(
        "The woman and the man stand about two arm's lengths apart on the walkway just left of the benches, facing "
        "each other. She stands on the left, upright and tense, her cross-body bag at her left hip. He stands on the "
        "right beside the end of a bench, holding his phone in both hands in front of his chest, looking at her.",
        subj("woman", "man"),
        [ev(0, "0 to 1.5", "She turns away from him and walks off down the platform towards the bottom left of the "
            "frame. He lowers his phone into his pocket and strides after her.",
            [("0 to 1.5", W + " turns away and walks off towards the camera"),
             ("0.3 to 1.5", M + " pockets his phone and strides after " + W)]),
         ev(1, "1.5 to 3.5", "From behind her right side he grabs her upper right arm with his left hand, arm "
            "straight, and she is jerked to a stop mid-step, her body leaning away from him. She looks back over her "
            "shoulder at him, alarmed.",
            [("1.5 to 2.2", M + " grabs the upper arm of " + W + " from behind"),
             ("2.0 to 3.5", W + " is held back, leaning away and looking back at " + M)]),
         ev(2, "3.5 to 6.5", "Keeping a tight grip he pulls her back towards him twice and leans his face towards "
            "hers. She plants her feet, leans away, reaches across with her left hand to push his hand off her arm "
            "and turns her head sharply away; their faces stay apart.",
            [("3.5 to 6.5", M + " pulls " + W + " back by the arm and leans towards her"),
             ("3.8 to 6.5", W + " pushes at the hand of " + M + " and turns her head away")]),
         ev(3, "6.5 to 8.5", "She wrenches her arm free, turns to face him and shoves him in the chest with both "
            "hands, arms straight. He stumbles two steps backwards towards the bench, arms out for balance.",
            [("6.5 to 7.2", W + " wrenches her arm free and turns to " + M),
             ("7.0 to 7.8", W + " shoves " + M + " in the chest with both hands"),
             ("7.4 to 8.5", M + " stumbles backwards towards the bench")]),
         ev(4, "8.5 to 10", "She backs away quickly towards the bottom left, holding her bag strap and watching "
            "him. He stands by the bench with his arms out.",
            [("8.5 to 10", W + " backs away from " + M + ", holding her bag strap"),
             ("8.5 to 10", M + " stands by the bench with his arms out")])])))

# 4. grab18 (v5 T864 = 54.0 s): 54-72 s in one 18 s simulation, paced to the story beats (A12 55 s, A13 60 s,
#    A14 65 s, A15 70 s); his face is kept a hand's width from hers (grab run 1 brought it very close at +5.5 s)
CLIPS.append(dict(
    name="grab18", t=864, duration=18.0,
    original=("The woman walks away from the man; he catches up and grabs her upper arm from behind and holds on; "
              "he yanks her back and she struggles to pull free; he pulls her closer and pushes his face towards "
              "hers while she turns her head hard away; she wrenches free and shoves him in the chest with both "
              "hands and he stumbles back."),
    cap=caption(
        CLIPS[2]["cap"]["init_frame_visual_description"],
        subj("woman", "man"),
        [ev(0, "0 to 1.5", "She turns away from him and walks off down the platform towards the bottom left of the "
            "frame. He pockets his phone and strides after her.",
            [("0 to 1.5", W + " turns away and walks off towards the camera"),
             ("0.3 to 1.5", M + " pockets his phone and strides after " + W)]),
         ev(1, "1.5 to 6", "From behind her right side he grabs her upper right arm with his left hand and holds "
            "on. She is jerked to a stop mid-step, leans away from him and looks back over her shoulder, alarmed and "
            "tense, her free hand clutching her bag strap.",
            [("1.5 to 2.3", M + " grabs the upper arm of " + W + " from behind"),
             ("2.0 to 6", W + " is held back, leaning away and looking back at " + M)]),
         ev(2, "6 to 11", "He yanks her back towards him by the arm. She plants her feet and pulls against his "
            "grip, reaching across with her left hand to prise his fingers off her arm, twisting her shoulder away.",
            [("6 to 11", M + " yanks " + W + " back by the arm and keeps hold"),
             ("6.5 to 11", W + " pulls against the grip and prises at the hand of " + M)]),
         ev(3, "11 to 16", "He drags her half a step closer and leans his face towards hers, stopping a hand's "
            "width away. She turns her head hard away from him and leans back as far as she can, her free hand "
            "pressed flat against his chest to keep him off.",
            [("11 to 13", M + " drags " + W + " closer and leans his face towards her"),
             ("11.5 to 16", W + " turns her head away, leans back and pushes against the chest of " + M)]),
         ev(4, "16 to 18", "She wrenches her arm free, turns to face him and shoves him in the chest with both "
            "hands, arms straight. He stumbles two steps backwards towards the bench, arms out for balance.",
            [("16 to 16.6", W + " wrenches her arm free and turns to " + M),
             ("16.4 to 17.2", W + " shoves " + M + " in the chest with both hands"),
             ("16.8 to 18", M + " stumbles backwards towards the bench")])])))

# 5. grab18b: as grab18, but A14's "leans his face towards hers" (grab18: read as an embrace/kiss for ~6 s) is
#    replaced by shouting at her from arm's length and jabbing a finger at her; faces stay well apart
import copy as _copy  # noqa: E402
_g = _copy.deepcopy(CLIPS[3])
_g["name"] = "grab18b"
_g["original"] = _g["original"].replace("he pulls her closer and pushes his face towards hers while she turns her "
                                        "head hard away", "he pulls her round and shouts at her from arm's length, "
                                        "jabbing a finger at her, while she leans back and pushes him away")
_g["cap"]["events"][3] = ev(3, "11 to 16", "Still gripping her arm he pulls her round to face him and shouts at her "
                            "from arm's length, jabbing a finger at her; their faces stay well apart. She leans back, "
                            "turns her head away and pushes against his chest with her free hand, arm straight.",
                            [("11 to 16", M + " shouts at " + W + " from arm's length, jabbing a finger at her"),
                             ("11.5 to 16", W + " leans back and pushes against the chest of " + M)])
CLIPS.append(_g)

# 6. after18 (story 72-90 s, A15 end to A18): starts from the LAST frame of grab18b seed 2 (picked 2026-11-19:
#    arm's-length struggle, faces apart, two-hand shove at +16 s), so the two PAN 2 shots join without a cut
CLIPS.append(dict(
    name="after18", t=1152, duration=18.0,
    original=("Right after she shoved him off, he catches his balance; she hurries away up the platform holding her "
              "bag strap and looking back; well away from him she turns, holds a palm out to tell him to stay back "
              "and phones for help; he spreads his arms and then points at her, staying by the bench; they stay "
              "well apart."),
    cap=caption(
        "The woman and the man stand facing each other about an arm's length apart on the walkway in the lower half "
        "of the frame, close to the camera. She stands on the left on the yellow line, tense, arms at her sides, her "
        "small black bag at her left hip, having just pushed him away. He stands on the right in front of the nearer "
        "bench, slightly off balance, one hand still reaching out towards her, mouth open.",
        subj("woman", "man"),
        [ev(0, "0 to 3", "He stumbles a step back towards the bench and catches his balance, arms out. She backs "
            "away from him two steps, holding the strap of her bag and watching him.",
            [("0 to 2", M + " stumbles back a step and catches his balance"),
             ("0.5 to 3", W + " backs away from " + M + ", holding her bag strap")]),
         ev(1, "3 to 8", "She turns and hurries away up the platform, away from the camera, walking along the "
            "yellow line with her hand on her bag strap and glancing back over her shoulder at him. He stays where "
            "he is in front of the bench with his arms out and does not follow her.",
            [("3 to 8", W + " hurries away up the platform, looking back at " + M),
             ("3 to 8", M + " stays in front of the bench with his arms out")]),
         ev(2, "8 to 13", "About ten paces up the platform, well away from him, she stops, turns to face him and "
            "holds one palm out towards him to tell him to stay back; with her other hand she takes her phone from "
            "her bag and lifts it to her ear. He spreads his arms wide, remonstrating, but stays by the bench and "
            "does not step towards her.",
            [("8 to 9.5", W + " turns to face " + M + " and holds her palm out"),
             ("9.5 to 13", W + " lifts her phone to her ear"),
             ("8.5 to 13", M + " spreads his arms wide, staying by the bench")]),
         ev(3, "13 to 18", "She stands still facing him, phone at her ear and palm out towards him. He stays by the "
            "bench and points at her with his arm outstretched. The two stay well apart until the end.",
            [("13 to 18", W + " stands still with her phone at her ear, palm out"),
             ("13.5 to 18", M + " points at " + W + " from beside the bench")])])))

# 7. after18b: after18 seed 1 lunged at her again at +0.3..0.8 s (ghosted arms, hand at her face) and brought her back
#    to ~3 m from him for the call; seed 2 lost the man. Same start frame; his retreat and her distance made explicit.
_a = _copy.deepcopy(CLIPS[5])
_a["name"] = "after18b"
_a["original"] = ("Right after she shoved him off, he staggers backwards to the bench and does not touch her again; she "
                  "hurries far away up the platform holding her bag strap and looking back; far from him she turns, "
                  "holds a palm out to tell him to stay back and phones for help; he spreads his arms and then points "
                  "at her from the bench; they stay far apart.")
_a["cap"]["events"][0] = ev(0, "0 to 3", "Straight away he staggers two steps backwards, away from her, towards the "
                            "bench, and catches his balance with his arms out to the sides; he does not reach for her or "
                            "touch her again. She backs away from him two steps, holding the strap of her bag and "
                            "watching him.",
                            [("0 to 2", M + " staggers backwards away from " + W + " towards the bench"),
                             ("0.5 to 3", W + " backs away from " + M + ", holding her bag strap")])
_a["cap"]["events"][2] = ev(2, "8 to 13", "Far up the platform, near the top of the frame and well away from him, she "
                            "stops, turns to face him and holds one palm out towards him to tell him to stay back; with "
                            "her other hand she takes her phone from her bag and lifts it to her ear. She does not walk "
                            "back towards him. He spreads his arms wide, remonstrating, but stays by the bench and does "
                            "not step towards her.",
                            [("8 to 9.5", W + " turns to face " + M + " from far up the platform and holds her palm out"),
                             ("9.5 to 13", W + " lifts her phone to her ear, staying where she is"),
                             ("8.5 to 13", M + " spreads his arms wide, staying by the bench")])
_a["cap"]["events"][3] = ev(3, "13 to 18", "She stays far up the platform, standing still facing him, phone at her ear "
                            "and palm out towards him. He stays by the bench and points at her with his arm "
                            "outstretched. The two stay far apart until the end.",
                            [("13 to 18", W + " stands still far up the platform, phone at her ear, palm out"),
                             ("13.5 to 18", M + " points at " + W + " from beside the bench")])
CLIPS.append(_a)

# 8. seat18 (story 18-36 s, A05-A07): user 2026-11-19: in r3 he sits "very differently, not realistically" - his hips
#    are behind the near seat with the near purple armrest across his lap. PAN 2 seats him from r3 T288 (he stands in
#    front of the bench beside her) on the seat right next to hers, between the armrests.
CLIPS.append(dict(
    name="seat18", t=288, duration=18.0,
    original=("On the station platform a man sits down right next to a woman on a bench although the rest of the "
              "bench and platform are free; he turns to her and talks at her while she keeps looking at her phone and "
              "shakes her head; he leans in towards her and she leans away from him."),
    cap=caption(
        "On the nearer of the two benches on the right the woman sits alone on the far seat of the bench, just in "
        "front of its far purple armrest, facing the walkway, looking down at the phone in both hands, her small "
        "black bag on the empty seat beside her. The man stands on the walkway right in front of the bench next to "
        "her, bending slightly at the waist to look down at her phone. The rest of the platform is empty.",
        subj("woman", "man"),
        [ev(0, "0 to 6", "She lifts her bag from the seat beside her onto her lap. He turns and sits down on that "
            "seat, right next to her on the side nearer the camera, between the purple armrests: his hips on the "
            "seat, his back to the backrest, his feet flat on the ground in front of the bench, his shoulder close "
            "to hers.",
            [("0 to 1.5", W + " lifts her bag onto her lap"),
             ("1 to 5", M + " sits down on the seat right next to " + W),
             ("5 to 6", M + " settles on the seat, feet on the ground")]),
         ev(1, "6 to 12", "Sitting upright, he turns his upper body towards her and talks at her with small hand "
            "gestures. She keeps looking down at her phone and shakes her head without looking at him.",
            [("6 to 12", M + " turns towards " + W + " and talks at her, gesturing"),
             ("8 to 10", W + " shakes her head, eyes on her phone")]),
         ev(2, "12 to 18", "He leans his torso in towards her side, still talking, his head a forearm's length from "
            "hers. She leans away towards the far armrest and turns her shoulder to him, holding her phone close; "
            "their heads stay apart.",
            [("12 to 18", M + " leans in towards " + W + ", talking"),
             ("12.5 to 18", W + " leans away to the far armrest and turns her shoulder to " + M)])])))

# 9. seat18b: seat18 s1 seated him correctly but she SMILED (read as friendly) and he reached into her lap for her bag
#    and phone; her mood and his hands are now explicit.
_s = _copy.deepcopy(CLIPS[-1])
_s["name"] = "seat18b"
_s["original"] = ("On the station platform a man sits down right next to a woman on a bench although the rest of the "
                  "bench and platform are free; she is uncomfortable and ignores him, unsmiling; he turns to her and "
                  "talks at her while she keeps looking at her phone and shakes her head; he leans in towards her and "
                  "she leans away from him.")
_s["cap"]["events"][0] = ev(0, "0 to 6", "Without looking up, she pulls her bag from the seat beside her onto her lap "
                            "herself. He straightens up, turns and sits down on that seat, right next to her on the side "
                            "nearer the camera, between the purple armrests: his hips on the seat, his back to the "
                            "backrest, his feet flat on the ground, his hands on his own knees, his shoulder close to "
                            "hers. He does not touch her, her bag or her phone. Her face stays tense and unsmiling.",
                            [("0 to 1.5", W + " pulls her own bag onto her lap without looking at " + M),
                             ("1 to 5", M + " sits down on the seat right next to " + W + ", hands on his knees"),
                             ("5 to 6", M + " settles on the seat, feet on the ground")])
_s["cap"]["events"][1] = ev(1, "6 to 12", "Sitting upright, he turns his upper body towards her and talks at her with "
                            "small hand gestures in front of his own chest. She keeps her eyes on her phone with a cold, "
                            "uncomfortable, unsmiling expression and shakes her head once without looking at him.",
                            [("6 to 12", M + " turns towards " + W + " and talks at her, gesturing"),
                             ("8 to 10", W + " shakes her head, unsmiling, eyes on her phone")])
CLIPS.append(_s)

# 10. seat18c: as seat18b, worded only positively (no "unsmiling" / "does not touch": negations name the very thing).
_c = _copy.deepcopy(CLIPS[-1])
_c["name"] = "seat18c"
_c["original"] = ("On the station platform a man sits down right next to a woman on a bench although the rest of the "
                  "bench and platform are free; she is annoyed and wary, frowning, and ignores him; he turns to her "
                  "and talks at her while she keeps looking at her phone and shakes her head; he leans in towards her "
                  "and she leans away from him.")
_c["cap"]["events"][0] = ev(0, "0 to 6", "Without looking up, she pulls her bag from the seat beside her onto her lap "
                            "herself, frowning. He straightens up, turns and sits down on that seat, right next to her on "
                            "the side nearer the camera, between the purple armrests: his hips on the seat, his back to "
                            "the backrest, his feet flat on the ground, both hands resting on his own knees, his shoulder "
                            "close to hers. Her face is annoyed and wary, lips pressed together.",
                            [("0 to 1.5", W + " pulls her own bag onto her lap, frowning"),
                             ("1 to 5", M + " sits down on the seat right next to " + W + ", hands on his own knees"),
                             ("5 to 6", M + " settles on the seat, feet on the ground")])
_c["cap"]["events"][1] = ev(1, "6 to 12", "Sitting upright, he turns his upper body towards her and talks at her with "
                            "small hand gestures in front of his own chest. She keeps her eyes on her phone, frowning and "
                            "annoyed, lips pressed together, and shakes her head once without looking at him.",
                            [("6 to 12", M + " turns towards " + W + " and talks at her, gesturing"),
                             ("8 to 10", W + " frowns and shakes her head, eyes on her phone")])
_c["cap"]["events"][2] = ev(2, "12 to 18", "He leans his torso in towards her side, still talking, his head a forearm's "
                            "length from hers. Frowning, she leans away towards the far armrest and turns her shoulder "
                            "and face away from him, holding her phone close; their heads stay a forearm's length apart.",
                            [("12 to 18", M + " leans in towards " + W + ", talking"),
                             ("12.5 to 18", W + " leans away to the far armrest, frowning, and turns her face away")])
CLIPS.append(_c)

# 11. seat2 (story 36-54 s, A08-A11): from the LAST frame of seat18b seed 1 (she wary, frowning; he seated right next to
#     her). Positive wording only; ends CALM (both standing still ~2 s) in the state the grab caption starts from.
def subj_mid(*people):
    """The r3 seated part (and so the PAN 2 chain from T288) shows her sweater MID blue; "pale-blue" made seat2 s1
    switch colour the moment she stood up."""
    s = subj(*people)
    for x in s:
        if x["display_name"].startswith("Woman"):
            x["display_name"] = "Woman in mid-blue sweater"
            x["subject_attribute"] = x["subject_attribute"].replace("pale-blue fluffy", "mid-blue fluffy")
    return s


CLIPS.append(dict(
    name="seat2", t=576, duration=18.0,
    original=("On the bench the man reaches towards the woman's forearm and pulls his hand back; he talks at her more "
              "and more insistently and slides closer; she leans away, frowning; then she stands up and steps out onto "
              "the walkway, and he stands up too by the end of the bench, holding his phone; they face each other."),
    cap=caption(
        "On the nearer bench on the right the woman sits on the far seat holding her phone in both hands, her small "
        "black bag on her lap, glancing sideways at the man with a wary frown. The man sits on the seat right next to "
        "her on the side nearer the camera, turned slightly towards her, forearms on his knees and hands clasped. The "
        "rest of the platform is empty.",
        subj("woman", "man"),
        [ev(0, "0 to 5", "He reaches his near hand towards her forearm, his fingers stopping just short of her "
            "sleeve, then draws the hand back to his knee. She pulls her arm in against her body and grips her bag, "
            "frowning.",
            [("0.5 to 2.5", M + " reaches towards the forearm of " + W + " and draws his hand back"),
             ("1 to 5", W + " pulls her arm in and grips her bag, frowning")]),
         ev(1, "5 to 10", "He talks at her more insistently, leaning towards her and gesturing with both hands in front "
            "of his own chest. She sits rigid, frowning, eyes on her phone, her shoulder turned to him.",
            [("5 to 10", M + " leans towards " + W + ", talking insistently and gesturing"),
             ("5 to 10", W + " sits rigid and frowning, shoulder turned to " + M)]),
         ev(2, "10 to 14", "He slides along the seat until his shoulder is right beside hers. She leans away against "
            "the far armrest, frowning, and turns her face away from him; their heads stay a forearm's length apart.",
            [("10 to 12", M + " slides closer along the seat to " + W),
             ("11 to 14", W + " leans away to the far armrest and turns her face away")]),
         ev(3, "14 to 18", "She stands up with her bag on its strap at her hip and takes two steps out onto the "
            "walkway, then turns to face him, tense. He stands up too and stays beside the end of the bench, holding "
            "his phone in both hands in front of his chest, looking at her. For the last two seconds both stand still, "
            "two arm's lengths apart, facing each other.",
            [("14 to 15.5", W + " stands up and steps out onto the walkway"),
             ("15 to 16", M + " stands up beside the end of the bench, holding his phone"),
             ("16 to 18", W + " and " + M + " stand still, two arm's lengths apart, facing each other")])])))

# 12. seat2b: seat2 s1 ended calm as planned but her sweater turned pale blue when she stood (caption colour), and the
#     escalation barely showed (both mostly looked at their phones). Mid-blue everywhere; his moves made bigger.
_b = _copy.deepcopy(CLIPS[-1])
_b["name"] = "seat2b"
_b["cap"]["subjects_lifecycle"] = subj_mid("woman", "man")
_b["cap"]["init_frame_visual_description"] = _b["cap"]["init_frame_visual_description"].replace(
    "her small black bag", "her mid-blue sweater sleeves pulled down, her small black bag")
_b["cap"]["events"][0] = ev(0, "0 to 5", "He turns his whole upper body towards her and stretches his near arm across "
                            "to her, his open hand stopping just short of her forearm, then pulls the hand back to his own "
                            "knee. She jerks her arm in against her body, clutches her bag to her stomach and glares at "
                            "him, frowning.",
                            [("0.5 to 2.5", M + " stretches his arm across towards the forearm of " + W +
                              " and pulls it back"),
                             ("1 to 5", W + " jerks her arm in, clutches her bag and glares at " + M)])
_b["cap"]["events"][1] = ev(1, "5 to 10", "Facing her, he talks at her insistently, leaning his torso towards her and "
                            "gesturing with both hands in front of his own chest, nodding and shrugging. She sits rigid "
                            "and frowning, eyes on her phone, her shoulder turned to him.",
                            [("5 to 10", M + " leans towards " + W + ", talking insistently, gesturing and shrugging"),
                             ("5 to 10", W + " sits rigid and frowning, shoulder turned to " + M)])
CLIPS.append(_b)

# 13. grabC (story 54-72 s): the grab18b recipe (seed 2 gave the struggle the user liked) from the LAST frame of seat2b
#     s1, mid-blue sweater; shout/shove a little earlier so the clip ENDS CALM (both still for the last 2 s) - grab18b
#     ended mid-lunge and every after-shot started with him lunging again.
_G = _copy.deepcopy([c for c in CLIPS if c["name"] == "grab18b"][0])
_G["name"] = "grabC"
_G["t"] = 864
_G["cap"]["subjects_lifecycle"] = subj_mid("woman", "man")
_G["cap"]["init_frame_visual_description"] = (
    "The woman and the man stand facing each other about an arm's length apart on the walkway just left of the "
    "nearer bench, in the middle of the frame. She stands on the left, upright and tense, in her mid-blue sweater, "
    "her small black bag on its strap at her left hip. He stands on the right beside the end of the bench, holding "
    "his phone in both hands in front of his chest, looking at her.")
_ev = _G["cap"]["events"]
_ev[3] = ev(3, "11 to 14", "Still gripping her arm he pulls her round to face him and shouts at her from arm's "
            "length, jabbing a finger at her; their faces stay well apart. She leans back, turns her head away and "
            "pushes against his chest with her free hand, arm straight.",
            [("11 to 14", M + " shouts at " + W + " from arm's length, jabbing a finger at her"),
             ("11.5 to 14", W + " leans back and pushes against the chest of " + M)])
_ev[4] = ev(4, "14 to 16", "She wrenches her arm free, turns to face him and shoves him in the chest with both "
            "hands, arms straight. He stumbles two steps backwards to the bench, arms out for balance.",
            [("14 to 14.6", W + " wrenches her arm free and turns to " + M),
             ("14.4 to 15.2", W + " shoves " + M + " in the chest with both hands"),
             ("14.8 to 16", M + " stumbles backwards to the bench")])
_ev.append(ev(5, "16 to 18", "He stands by the bench catching his breath, arms hanging at his sides. She stands three "
              "steps away from him holding her bag strap, watching him. For these two seconds both stand still.",
              [("16 to 18", M + " stands still by the bench, arms at his sides"),
               ("16 to 18", W + " stands still three steps away, holding her bag strap")]))
CLIPS.append(_G)

# 14. grabD: grabC s2 put him directly BEHIND her, pressed to her back, hands near her hips (+3..5.6 s: a hold from
#     behind) and the shove became her arm swinging over his head with faces close. "from behind" removed: he stays
#     BESIDE her at arm's length; the shove is two straight arms to his chest with a clear gap.
_D = _copy.deepcopy(_G)
_D["name"] = "grabD"
_D["original"] = _D["original"].replace("from behind", "beside her at arm's length")
_e = _D["cap"]["events"]
_e[1] = ev(1, "1.5 to 6", "He catches up on her right side and, standing beside her at arm's length, grabs her upper "
           "right arm with his left hand and holds on, his arm straight. She is jerked to a stop mid-step, leans away "
           "from him to her left and looks round at him, alarmed and tense, her free hand clutching her bag strap. A "
           "clear gap stays between their bodies.",
           [("1.5 to 2.3", M + " grabs the upper arm of " + W + " at arm's length, standing beside her"),
            ("2.0 to 6", W + " is held back, leaning away and looking round at " + M)])
_e[4] = ev(4, "14 to 16", "She wrenches her arm free, turns to face him and, with a step between them, shoves him "
           "in the chest with both hands, both arms straight out in front of her. He stumbles two steps backwards to "
           "the bench, arms out for balance.",
           [("14 to 14.6", W + " wrenches her arm free and turns to face " + M),
            ("14.4 to 15.2", W + " shoves " + M + " in the chest with both hands, arms straight"),
            ("14.8 to 16", M + " stumbles backwards to the bench")])
CLIPS.append(_D)

# 15. afterC (story 72-90 s, A15 end..A18): from the LAST frame of grabD s2, which ends calm (both still, well apart:
#     she on the walkway at the left, he beside the near bench). Mid-blue; she stays in the upper half of the frame.
CLIPS.append(dict(
    name="afterC", t=1152, duration=18.0,
    original=("After the struggle she backs away and walks up the platform, looking back; well away from him, still "
              "in view, she turns, holds a palm out to tell him to stay back and phones for help; he stays by the "
              "bench, spreads his arms and then points at her; they stay well apart."),
    cap=caption(
        "The woman stands on the walkway at the left of the frame on the yellow line, tense, arms at her sides, her "
        "small black bag on its strap at her hip, looking towards the man. The man stands on the right beside the "
        "nearer bench, a few metres from her, arms at his sides, looking at her. Both are still, well apart.",
        subj_mid("woman", "man"),
        [ev(0, "0 to 3", "She takes two steps backwards away from him, holding the strap of her bag and watching him. "
            "He stays standing beside the bench and spreads his arms.",
            [("0 to 3", W + " backs away from " + M + ", holding her bag strap"),
             ("0.5 to 3", M + " stays beside the bench and spreads his arms")]),
         ev(1, "3 to 8", "She turns and walks quickly up the platform, away from the camera, along the yellow line, "
            "her hand on her bag strap, glancing back over her shoulder at him, until she is about eight paces away "
            "from him in the upper half of the frame. He stays beside the bench.",
            [("3 to 8", W + " walks quickly up the platform, glancing back at " + M),
             ("3 to 8", M + " stays beside the bench, watching her")]),
         ev(2, "8 to 13", "Still in the upper half of the frame, she stops, turns to face him and holds one palm out "
            "towards him to tell him to stay back; with her other hand she takes her phone from her bag and lifts it "
            "to her ear. He spreads his arms wide, remonstrating, and stays beside the bench.",
            [("8 to 9.5", W + " turns to face " + M + " and holds her palm out"),
             ("9.5 to 13", W + " lifts her phone to her ear, staying where she is"),
             ("8.5 to 13", M + " spreads his arms wide beside the bench")]),
         ev(3, "13 to 18", "She stands still facing him, phone at her ear and palm out towards him. He stays beside "
            "the bench and points at her with his arm outstretched. The two stay well apart until the end.",
            [("13 to 18", W + " stands still with her phone at her ear, palm out"),
             ("13.5 to 18", M + " points at " + W + " from beside the bench")])])))

# 16. afterD: afterC s1 had no lunge (calm start worked) but she kept walking to the top edge (only her legs in view
#     from +12 s), hiding the palm and the call. She now stops at a landmark and stays there, fully in view.
_A = _copy.deepcopy(CLIPS[-1])
_A["name"] = "afterD"
_A["cap"]["events"][1] = ev(1, "3 to 8", "She turns and walks up the platform along the yellow line, about five "
                            "paces, glancing back over her shoulder at him, and stops level with the far end of the "
                            "farther bench, in the middle of the frame, her whole body in view. He stays beside the "
                            "nearer bench.",
                            [("3 to 7", W + " walks five paces up the platform, glancing back at " + M),
                             ("7 to 8", W + " stops level with the far end of the farther bench"),
                             ("3 to 8", M + " stays beside the nearer bench, watching her")])
_A["cap"]["events"][2] = ev(2, "8 to 13", "Standing on that spot, in the middle of the frame, she turns to face him and "
                            "holds one palm out towards him to tell him to stay back; with her other hand she takes her "
                            "phone from her bag and lifts it to her ear. He spreads his arms wide, remonstrating, and "
                            "stays beside the bench.",
                            [("8 to 9.5", W + " turns to face " + M + " and holds her palm out"),
                             ("9.5 to 13", W + " lifts her phone to her ear, standing on the same spot"),
                             ("8.5 to 13", M + " spreads his arms wide beside the bench")])
_A["cap"]["events"][3] = ev(3, "13 to 18", "She stays on the same spot in the middle of the frame, standing still "
                            "facing him, phone at her ear and palm out towards him. He stays beside the bench and points "
                            "at her with his arm outstretched. The two stay well apart until the end.",
                            [("13 to 18", W + " stands still on the same spot, phone at her ear, palm out"),
                             ("13.5 to 18", M + " points at " + W + " from beside the bench")])
# user 2026-11-20: in the preview he holds a mobile phone up at the end (carried over from the grab's start, where he
# held his phone). His hands are now described as empty everywhere in this clip (positive wording, no "phone" for him).
def _empty_hands(o):
    if isinstance(o, dict):
        return {k: _empty_hands(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_empty_hands(v) for v in o]
    if isinstance(o, str):
        for a, b in [("arms at his sides, looking at her", "his empty hands hanging at his sides, looking at her"),
                     ("stays standing beside the bench and spreads his arms",
                      "stays standing beside the bench and spreads his arms, both hands empty and open"),
                     ("He spreads his arms wide, remonstrating", "He spreads his arms wide, empty palms open, "
                      "remonstrating"),
                     ("spreads his arms wide beside the bench", "spreads his arms wide beside the bench, empty "
                      "palms open"),
                     ("points at her with his arm outstretched", "points at her with the bare index finger of his "
                      "empty right hand, arm outstretched, his left hand empty at his side"),
                     ("points at " + W + " from beside the bench", "points at " + W + " with an empty hand from "
                      "beside the bench")]:
            o = o.replace(a, b)
    return o


_A["cap"] = _empty_hands(_A["cap"])
CLIPS.append(_A)

# 16b. afterE: afterD s1 removed his phone, but walking "up the platform" took her back next to him by the benches,
#      smiling, so the ending read as a friendly chat. She now backs away towards the camera (lower left), the gap
#      grows, she stays fully in view in the lower half, frowning, and makes the call from there.
_F = _copy.deepcopy(_A)
_F["name"] = "afterF"
_F["original"] = ("After the struggle she backs away from him towards the camera, frowning and upset; well away from "
                  "him, fully in view, she holds a palm out to tell him to stay back and phones for help; he stays by "
                  "the bench with empty hands, spreads his arms and then points at her; they stay well apart.")
_F["cap"]["events"][0] = ev(0, "0 to 3", "Frowning and upset, she takes three slow steps backwards away from him, "
                            "towards the camera and to the left, watching him, holding the strap of her bag. He stays "
                            "standing beside the bench and spreads his arms, both hands empty and open.",
                            [("0 to 3", W + " backs away from " + M + " towards the camera, frowning"),
                             ("0.5 to 3", M + " stays beside the bench, empty hands open")])
_F["cap"]["events"][1] = ev(1, "3 to 8", "She keeps backing away towards the bottom left of the frame until she "
                            "stands just left of the yellow line, in the lower half of the frame, about six paces from "
                            "him, her whole body in view, and stops there. Her face is serious and anxious. He stays "
                            "beside the nearer bench, watching her.",
                            [("3 to 7", W + " backs away to the lower left of the frame, beside the yellow line"),
                             ("7 to 8", W + " stops, about six paces from " + M),
                             ("3 to 8", M + " stays beside the nearer bench, watching her")])
_F["cap"]["events"][2] = ev(2, "8 to 13", "Standing on that spot in the lower half of the frame, frowning, she holds "
                            "one palm out towards him to tell him to stay back; with her other hand she takes her phone "
                            "from her bag and lifts it to her ear, speaking urgently. He spreads his arms wide, empty "
                            "palms open, remonstrating, and stays beside the bench.",
                            [("8 to 9.5", W + " holds her palm out towards " + M + ", frowning"),
                             ("9.5 to 13", W + " lifts her phone to her ear and speaks urgently, on the same spot"),
                             ("8.5 to 13", M + " spreads his arms wide beside the bench, empty palms open")])
_F["cap"]["events"][3] = ev(3, "13 to 18", "She stays on the same spot in the lower half of the frame, standing still "
                            "facing him, anxious, phone at her ear and palm out towards him. He stays beside the bench "
                            "and points at her with the bare index finger of his empty right hand, arm outstretched, his "
                            "left hand empty at his side. The two stay about six paces apart until the end.",
                            [("13 to 18", W + " stands still on the same spot, phone at her ear, palm out"),
                             ("13.5 to 18", M + " points at " + W + " with an empty hand from beside the bench")])
CLIPS.append(_F)

# 16c. afterG: grabE s2 PICKED (2026-11-20). It ends with her at the lower left on the yellow line (back to camera,
#      feet near the bottom edge) and him mid-frame ~1.5 m away. She has no room to back off, so HE retreats to the
#      nearer bench and she holds her spot, frowning, palm out, and makes the call. Empty hands for him throughout.
_G = _copy.deepcopy(_F)
_G["name"] = "afterG"
_G["original"] = ("After the struggle he backs away from her to the bench while she holds her ground, frowning and "
                  "upset; she holds a palm out to tell him to stay back and phones for help; he stays by the bench "
                  "with empty hands, spreads his arms and then points at her; they stay well apart.")
_G["cap"]["init_frame_visual_description"] = (
    "The woman stands at the lower left of the frame on the yellow line, her back half to the camera, tense, "
    "arms at her sides, her small black bag on its strap at her hip, facing the man. The man stands in the middle "
    "of the frame, about two paces from her, his empty hands hanging at his sides, looking at her. The nearer "
    "bench is behind him on the right. Both are still.")
_G["cap"]["events"] = [
    ev(0, "0 to 4", "He backs away from her, step by step, to the nearer bench at the right, his empty hands open "
       "at his sides, watching her. She stays on her spot at the lower left beside the yellow line, frowning and "
       "upset, turning her head to watch him, holding the strap of her bag.",
       [("0 to 4", M + " backs away from " + W + " to the nearer bench, empty hands open"),
        ("0 to 4", W + " stays on her spot at the lower left, frowning, watching " + M)]),
    ev(1, "4 to 8", "He stands beside the nearer bench, about five paces from her, and spreads his arms, empty palms "
       "open. She turns half towards him, her face serious and anxious, and holds one palm out towards him to tell "
       "him to stay back, staying on the same spot.",
       [("4 to 8", M + " stands beside the nearer bench and spreads his arms, empty palms open"),
        ("4.5 to 8", W + " turns half towards " + M + " and holds her palm out, on the same spot")]),
    ev(2, "8 to 13", "Keeping her palm out towards him, with her other hand she takes her phone from her bag and "
       "lifts it to her ear, speaking urgently, on the same spot at the lower left. He stays beside the bench, "
       "spreading his arms wide, empty palms open, remonstrating.",
       [("8 to 13", W + " lifts her phone to her ear and speaks urgently, palm out, on the same spot"),
        ("8 to 13", M + " stays beside the bench, arms spread wide, empty palms open")]),
    ev(3, "13 to 18", "She stands still on the same spot, anxious, phone at her ear and palm out towards him. He "
       "stays beside the bench and points at her with the bare index finger of his empty right hand, arm "
       "outstretched, his left hand empty at his side. The two stay about five paces apart until the end.",
       [("13 to 18", W + " stands still on the same spot, phone at her ear, palm out"),
        ("13.5 to 18", M + " points at " + W + " with an empty hand from beside the bench")])]
CLIPS.append(_G)

# 17. grabE: grabD s2 kept, but at +3..5 s side by side with his hand on her arm they can read as walking arm in arm,
#     and the shove (+14.3..15) was a tangle with her head by his chest. The hold now reads as a pull she fights (body
#     angled hard away, free hand pushing his wrist); the shove has a step back first, then two flat palms.
_E = _copy.deepcopy(_D)
_E["name"] = "grabE"
_x = _E["cap"]["events"]
_x[1] = ev(1, "1.5 to 6", "He catches up on her right side and grabs her upper right arm with his left hand at arm's "
           "length, pulling her back as she tries to walk on. She leans her whole body hard away from him, angled "
           "away, twists round to face him and pushes at his wrist with her free hand, alarmed and tense. A clear gap "
           "stays between their bodies.",
           [("1.5 to 2.3", M + " grabs the upper arm of " + W + " at arm's length and pulls her back"),
            ("2.0 to 6", W + " leans hard away, twists round to " + M + " and pushes at his wrist")])
_x[4] = ev(4, "14 to 16", "She wrenches her arm free and steps back to arm's length, then pushes him away with both "
           "flat palms on his chest, both arms straight out, her head held back. He stumbles two steps backwards to "
           "the bench, arms out for balance.",
           [("14 to 14.6", W + " wrenches her arm free and steps back to arm's length"),
            ("14.6 to 15.2", W + " pushes " + M + " away with both palms on his chest, arms straight"),
            ("15 to 16", M + " stumbles backwards to the bench")])
CLIPS.append(_E)


def main():
    reqs, poss = [], []
    for c in CLIPS:
        reqs.append({"type": "i2v", "original_prompt": c["original"], "duration_sec": c["duration"],
                     "relative_path": f"{c['name']}.mp4", "image_path": os.path.join(D, f"{c['name']}_start.png")})
        poss.append({"refined_prompt": json.dumps(c["cap"], ensure_ascii=False, separators=(",", ":"),
                                                  allow_nan=False)})
    json.dump(reqs, open(os.path.join(D, "request.json"), "w"), indent=1)
    json.dump(poss, open(os.path.join(D, "positive.json"), "w"), indent=1)
    print("wrote", len(reqs), "requests")


if __name__ == "__main__":
    main()
