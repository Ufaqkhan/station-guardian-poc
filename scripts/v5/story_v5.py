"""Story A, v5: re-staged for generation (same two invented characters, same real GP02 view, 18 beats x 5 s = 90 s).

Why a new staging (lessons from v3/v4, which copied the motion of the delivered PoC takes):
  - seated people must sit upright; the takes had him reclining / lying along the bench for most of the escalation;
  - heads must stay apart (script hard limit: their faces never touch); the takes put his head on hers;
  - fine hand contact on a seated, overlapping pair is unreadable from a high CCTV camera and is where the generator
    made artefacts (extra head, merged sweaters); large, standing body language reads clearly and renders cleanly;
  - the shove read as raised hands while seated; standing, at arm's length, it is unmistakable.
So: the walk-in, the sitting down and the final stand-off keep the (good) motion of the takes; the escalation is
re-choreographed seated-upright, and the grab / shove / escape happen standing in the walkway in front of the bench.

Hard limits (unchanged): both adults; nothing sexual; no kissing; faces never touch; a shove, never a strike; no
weapons, injuries or other people.

Each beat: id, t0 (s), panel (storyboard panel), behaviour (label for the detector), tier, see (what the camera
sees: on-screen text and the generation prompt), stage (how the motion for the beat is built, see choreo_v5.py),
cue (optional, prompt only: who sits where, so the generator keeps them in place).
"""

BEATS = [
    dict(id="A01", t0=0, panel="1 Baseline", behaviour="waiting stationary", tier="T0",
         see="A young woman sits alone on the middle seat of the near bench, her bag on her lap, looking at her phone. "
             "Nobody else is on the platform.",
         stage="her: take A01 (seated, phone)"),
    dict(id="A02", t0=5, panel="1 Baseline", behaviour="waiting stationary", tier="T0",
         see="A man comes into view at the far end of the platform and walks down the walkway towards the camera at an "
             "ordinary pace. She does not look up.",
         stage="her: take A02; him: take A02 walk-in"),
    dict(id="A03", t0=10, panel="1 Baseline", behaviour="walking through", tier="T0",
         see="He walks past the empty far bench without stopping and keeps coming towards the near bench, looking at "
             "her.",
         stage="her: take A03; him: take A03 walk"),
    dict(id="A04", t0=15, panel="2 Space encroachment", behaviour="personal space encroachment", tier="T1",
         see="He stops right next to the near bench, standing over the end seat beside her, facing her. She glances "
             "up and goes back to her phone.",
         stage="her: take A04; him: take A04 (stops beside the bench)"),
    dict(id="A05", t0=20, panel="2 Space encroachment", behaviour="unwanted proximity seated", tier="T2",
         see="He sits down on the seat right next to her, although the rest of this bench and the whole far bench "
             "are empty. Both sit upright. She keeps her eyes on her phone.",
         stage="her: take A05; him: take A05 sit-down, upright-corrected"),
    dict(id="A06", t0=25, panel="3 Unsolicited engagement", behaviour="low level harassment gesture", tier="T2",
         see="He turns his head and shoulders towards her and talks to her. She gives a short shake of the head "
             "without looking up.",
         stage="seated upright; his upper body turned to her, small talking gestures; her head shake"),
    dict(id="A07", t0=30, panel="3 Unsolicited engagement (she is avoidant)", behaviour="low level harassment gesture",
         tier="T2",
         see="He keeps talking and leans towards her from the waist, back straight. She leans away from him and turns "
             "her shoulder to him, still holding her phone.",
         stage="seated upright; him leaning in (torso to her side), her leaning away"),
    dict(id="A08", t0=35, panel="3 Unsolicited engagement", behaviour="low level harassment gesture", tier="T2",
         see="He gestures at her phone with one hand, his hand coming close to her arm. She pulls her bag round onto "
             "her lap between them.",
         stage="seated; his near hand reaches towards her forearm and back; her bag to her lap"),
    dict(id="A09", t0=40, panel="4 Escalating animation", behaviour="low level harassment gesture", tier="T2",
         cue="He sits on the end seat nearest the camera, she on the next seat along.",
         see="He leans right in towards her, his shoulder almost against hers. She leans away from him and turns her shoulder to him, holding her "
             "phone close.",
         stage="seated, both stay in their seats (a slide along the bench made the generator swap them); his lean "
               "in deepens, her lean away deepens"),
    dict(id="A10", t0=45, panel="4 Moves closer still", behaviour="unwanted proximity seated", tier="T2",
         cue="He sits on the end seat nearest the camera, she on the next seat along.",
         see="He stays pressed close beside her, hunched towards her, talking at her. She sits rigid, looking down "
             "at her phone.",
         stage="seated; no new gesture (an arm along the backrest behind her is hidden from this camera: the "
               "generator dropped it)"),
    dict(id="A11", t0=50, panel="5 Physical contact (she tries to leave)", behaviour="low level harassment gesture",
         tier="T2",
         cue="Her small black bag stays on its strap at her side the whole time.",
         see="She has had enough: she stands up, her bag on her shoulder, and steps away from the bench. He gets "
             "straight up after her.",
         stage="her: the take's rise + one step, from her seat; him: the take's rise, feet in place. (No seated touch: "
               "from this camera the pair overlap and every seated touch made the generator swap them.)"),
    dict(id="A12", t0=55, panel="5 Physical contact", behaviour="unwanted touching", tier="T3",
         cue="Her small black bag stays on its strap at her side the whole time.",
         see="She walks away from him towards the camera, but he catches up beside her and grabs her by the upper "
             "arm from behind. She is held back mid-step and leans away from him, looking away.",
         neg="handshake, shaking hands, holding hands, hand in hand, hugging, embracing, dancing",
         stage="r3: she walks off (take's walk-away stride); he catches up on her right and grips her near upper arm "
               "(his hand near her shoulder, never at her hand); held mid-stride, leaning away; one hard yank ~58 s"),
    dict(id="A13", t0=60, panel="5 Physical contact (she remains avoidant)", behaviour="unwanted touching", tier="T3",
         cue="Her small black bag stays on its strap at her side the whole time.",
         see="He keeps a tight grip on her upper arm and yanks her back towards him. She pulls away against his grip "
             "and tries to push his hand off her arm with her other hand.",
         neg="handshake, shaking hands, holding hands, hand in hand, hugging, embracing, dancing",
         stage="r3: grip held on her upper arm; two yanks; from ~61 s her free hand crosses her body to his hand"),
    dict(id="A14", t0=65, panel="6 Attempted assault", behaviour="grab or assault attempt", tier="T4",
         cue="Her small black bag stays on its strap at her side the whole time.",
         see="He drags her closer by the arm and pushes his face towards hers. She turns her head hard away and leans "
             "back as far as she can, her free hand pushing against his chest; their faces never touch.",
         neg="handshake, shaking hands, holding hands, hand in hand, hugging, embracing, dancing",
         stage="r3: grip on her upper arm; pull half a step, his lean-in, her lean back + head turned away, free hand "
               "on his chest"),
    dict(id="A15", t0=70, panel="6 Attempted assault (she pushes back)", behaviour="grab or assault attempt",
         tier="T4",
         cue="Her small black bag stays on its strap at her side the whole time.",
         see="She wrenches her arm free, turns to him and shoves him in the chest with both hands, arms straight. He "
             "stumbles back two steps.",
         stage="standing; her two-hand shove (arms straight to his chest); his stagger back two steps"),
    dict(id="A16", t0=75, panel="6 Attempted assault (aftermath begins)", behaviour="grab or assault attempt",
         tier="T4",
         cue="Her small black bag stays on its strap at her side the whole time.",
         see="She hurries away up the platform, holding the strap of her bag, and turns to look back at him. He stays "
             "where he is, arms out.",
         stage="her: walk away up the walkway (take A16/A17 path); him: standing by the bench, arms out"),
    dict(id="A17", t0=80, panel="6 Aftermath", behaviour="confrontational posture", tier="T3",
         see="Well away from him, she turns to face him, holds a palm out towards him (“stay back”) and "
             "lifts her phone to her ear. He spreads his arms wide, remonstrating, without stepping towards her.",
         stage="take A17 (both)"),
    dict(id="A18", t0=85, panel="6 Aftermath", behaviour="confrontational posture", tier="T3",
         see="She stands still, phone to her ear, palm out. He stays by the bench and points at her. The clip ends on "
             "this tableau, the two of them well apart.",
         stage="take A18 (both)"),
]

TWIN = []
ALL = {b["id"]: b for b in BEATS}
