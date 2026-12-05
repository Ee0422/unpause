"""Analysis + feedback layer: real-time nudges + throttled coaching tips.

Two feedback speeds (mirrors the core-architecture PDF's dual-speed design):
- INSTANT nudges: state changes rendered immediately (expression flipped to
  tension, gaze away) - no throttling, the UI shows them live.
- COACHING tips: actionable improvement advice, event-triggered with
  anti-nuisance counting + cooldowns so the user isn't spammed.
"""

import time

# Anti-nuisance: only surface a tip after the same signal repeats, and cool
# down so the user isn't spammed.
REPEAT_THRESHOLD = 2       # same-type anomalies before a tip fires
COOLDOWN_S = 25.0

# ---------------------------------------------------------------------------
# Coaching tip library (2026 interview practice):
# behavioral-interview + virtual-interview best practices: anchor to camera,
# micro-smile at greetings/conclusions, exhale before answering, ground
# posture, structure answers (conclusion first), neutral resting face.
# Each: (title, actionable body, severity 0-1)
# ---------------------------------------------------------------------------
EXPRESSION_TIPS = {
    "distress": {
        "title": "Strain is showing on your face",
        "body": "Your brows are knitted and jaw clenched - on camera this reads as stress or discomfort, even when you're just concentrating. Reset: unclench the jaw, drop the shoulders, lift the brows. A slow exhale through the nose softens the whole face in about two seconds.",
        "severity": 0.8,
        "signal": "distress",
    },
    "anger": {
        "title": "Critical micro-expression leaked",
        "body": "A judging look slipped through - interviewers read this as disagreement even when you're just concentrating. Think 'curious', not 'evaluating': relax the mouth corners and lift the brows slightly.",
        "severity": 0.8,
        "signal": "anger",
    },
    "sad": {
        "title": "Low-energy expression",
        "body": "Your expression is reading flat-to-down, which drains perceived enthusiasm. Lift your gaze to the camera and give a small pre-answer smile - enthusiasm is scored in nearly every rubric.",
        "severity": 0.6,
        "signal": "sad",
    },
    "flat": {
        "title": "Expression has gone flat",
        "body": "You've been neutral for a while. Add micro-expressions: nod while listening, smile briefly at greetings and your closing line, and let your brows move when you make a point. A fully static face reads as disengaged on camera.",
        "severity": 0.4,
        "signal": "flat",
    },
    "smile_hold": {
        "title": "Great expression - hold this",
        "body": "Your smile and engagement are landing well right now. This is the version of you the interviewer should see for openings and closings.",
        "severity": 0.0,
        "signal": "positive",
        "positive": True,
    },
}

GAZE_TIPS = {
    "left": {
        "title": "You drifted off-camera (your left)",
        "body": "Looking away for too long reads as reading notes or losing interest. Anchor your eyes near the camera lens; it's fine to glance down briefly to think, then come back between sentences.",
        "severity": 0.6,
        "signal": "gaze_left",
    },
    "right": {
        "title": "You drifted off-camera (your right)",
        "body": "Bring your eyes back to the lens between sentences - a re-anchor at the start and end of each answer is enough; you don't need a fixed stare.",
        "severity": 0.6,
        "signal": "gaze_right",
    },
}

DISTRESS_TIP = {
    "title": "Stress signals stacking up",
    "body": "Strain and stress signals are rising together - brows knitted, chest tight. Name it silently ('this is adrenaline, not danger'), slow one exhale, then deliver your first sentence slowly - the rest follows.",
    "severity": 0.9,
    "signal": "distress",
}

OUTFIT_TIPS = {
    "clash": {
        "title": "Outfit colors may clash",
        "body": "Your palette sits in the muddy mid-hue range. Swap one piece to a neutral - charcoal, navy, white, or beige - and neutrals will settle the whole look.",
        "severity": 0.6,
    },
    "plain": {
        "title": "Tidy but low-presence outfit",
        "body": "Very neutral palette: safe, but you'll blend into a grid of candidates on screen. Add one controlled accent near the face - a tie, scarf, pocket square, or earrings.",
        "severity": 0.3,
    },
    "bold": {
        "title": "High-saturation palette",
        "body": "Strong colors read as confident energy - great for creative roles. For formal panels, mute one item to business-neutral so the outfit doesn't outcompete your face on camera.",
        "severity": 0.3,
    },
    "dark": {
        "title": "Palette reads dark on camera",
        "body": "Dark layers recede on webcam. Add a lighter layer near your face (shirt/blouse) so your head doesn't float on a dark rectangle.",
        "severity": 0.4,
    },
    "good": {
        "title": "Outfit looks professional",
        "body": "Cohesive, camera-friendly palette. Keep it - this is doing quiet work for your first impression.",
        "severity": 0.0,
        "positive": True,
    },
}

AURA_NOTES = {
    "composed": ("Composed aura", "Calm authority - ideal for formal panels and senior interviewers.", 0.0, True),
    "balanced": ("Balanced aura", "Approachable and steady - fits almost any interview format.", 0.0, True),
    "bold": ("Bold aura", "Energetic presence. Pair with structured pieces so the energy reads as credible, not chaotic.", 0.3, False),
    "understated": ("Understated aura", "Safe but quiet. Raise presence with texture or one accent color near the face.", 0.4, False),
}

POSITIONING_TIP = {
    "title": "Sit back so your chest is visible",
    "body": "The camera can only see your face right now, so your outfit "
            "cannot be judged. Move back until your chest and shoulders are "
            "in frame, then press 4 again - the outfit analysis needs the "
            "torso, not just the head.",
    "severity": 0.7,
}

GROOMING_TIPS = {
    "hair": {
        "title": "Hair needs a quick tidy",
        "body": "Your hairline looks uneven on camera. Finger-comb or smooth it down before you go live - a clean silhouette around the face photographs noticeably sharper.",
        "severity": 0.5,
    },
    "skin_shine": {
        "title": "Shine on your forehead",
        "body": "Camera lights amplify forehead shine. Blot with tissue or use translucent powder / matte sunscreen - matte skin reads as polished on webcam.",
        "severity": 0.4,
    },
    "skin_uneven": {
        "title": "Switch to a more professional outfit",
        "body": "Patchy contrast around your face reads as tiredness on camera. The quickest fix is your outfit: change into a solid, mid-tone professional piece - a collared shirt in white, light blue, or grey. Avoid busy patterns and high-contrast stripes near the face; solid structured fabrics even out your on-camera appearance better than any quick skincare fix.",
        "severity": 0.8,
    },
    "wrinkles": {
        "title": "Outfit looks wrinkled",
        "body": "Creases across the torso read as carelessness on camera. Iron or steam the outfit, and re-smooth the shoulders if you've been sitting - it takes ten seconds and shows.",
        "severity": 0.6,
    },
    "good_grooming": {
        "title": "Grooming looks sharp",
        "body": "Hair tidy, skin even, outfit smooth - your on-camera presentation is doing its job. Keep this standard.",
        "severity": 0.0,
        "positive": True,
    },
}

FORMALITY_TIPS = {
    "underdressed": {
        "title": "Outfit reads casual for an interview",
        "body": "Add one formal layer - a blazer or structured jacket instantly lifts a casual base. If the interview is online, formality from the chest up is what counts.",
        "severity": 0.6,
    },
    "tshirt": {
        "title": "T-shirt / casual top detected - level up to smart-professional",
        "body": "An open neckline reads casual on camera. For interviews, wear a collared shirt (button-up, or polo at minimum) - navy or white photographs best. A blazer over it instantly reads 'hired'. No formal wear? A plain dark crew-neck with a structured jacket is the closest acceptable alternative.",
        "severity": 0.8,
    },
    "overdressed": {
        "title": "Very formal palette for the setting",
        "body": "Full business-formal works for finance/law panels; for startups it can read stiff. Soften with one relaxed piece if you know the culture is casual.",
        "severity": 0.3,
    },
    "well_formal": {
        "title": "Formality level is on point",
        "body": "The palette and structure match interview expectations - professional without being stiff. Keep it.",
        "severity": 0.0,
        "positive": True,
    },
}


class RatingAggregator:
    """Rolls frame-level signals into the 0-100 criteria report.

    confidence blends VOICE signals (energy vs personal baseline, speech
    pace, pause frequency - per the core-architecture PDF's detection layer)
    with facial steadiness (low distress, few away-glances). Voice absent →
    falls back to face-only confidence.
    """

    # voice confidence sub-weights (PDF: Pause + RMS envelope + speech Rate)
    W_ENERGY = 0.45
    W_PACE = 0.30
    W_PAUSES = 0.25

    def __init__(self):
        self.expression_scores = []
        self.away_durations = []
        self.distress_zs = []
        self.states = {"smile": 0, "distress": 0, "neutral": 0}
        self.outfit = None
        self.voice_states = []      # voice monitor state dicts
        self.face_confidence_frames = 0  # frames with steady expression + gaze

    def update(self, etype, value):
        if etype == "expression_professionalism" and value.get("score") is not None:
            self.expression_scores.append(max(-1.5, min(1.5, value["score"])))
        elif etype == "looking_away":
            self.away_durations.append(value["duration_s"])
        elif etype == "distress_level" and value.get("z") is not None:
            self.distress_zs.append(value["z"])
        elif etype == "expression_state":
            self.states[value["state"]] = self.states.get(value["state"], 0) + 1
            if value["state"] != "distress":
                self.face_confidence_frames += 1
        elif etype == "voice_state":
            self.voice_states.append(value)
        elif etype == "outfit_rating":
            self.outfit = value

    # ---- voice-based confidence sub-score --------------------------------
    def _voice_confidence(self):
        """0-1 from voice tone (energy vs baseline) + speed (pace) + pauses."""
        if not self.voice_states:
            return None
        live = [v for v in self.voice_states if not v.get("calibrating") and v.get("energy_ratio")]
        if not live:
            return None
        # energy: speaking at-or-above personal baseline = confident tone
        er = [v["energy_ratio"] for v in live if v.get("energy_ratio")]
        energy_score = min(1.0, sum(min(1.25, max(0.5, e)) for e in er) / len(er) / 1.0)
        # pace: sweet spot ~2.2-4.5 peaks/s; too slow = hesitant, too fast = rushing
        paces = [v["pace_peaks_per_s"] for v in live if v.get("pace_peaks_per_s") is not None]
        pace_score = 0.0
        if paces:
            p = sum(paces) / len(paces)
            if 2.2 <= p <= 4.5:
                pace_score = 1.0
            elif p < 2.2:
                pace_score = max(0.0, 1.0 - (2.2 - p) / 1.2)
            else:
                pace_score = max(0.0, 1.0 - (p - 4.5) / 2.0)
        # pauses: fewer long pauses = steadier delivery
        pauses = [v["recent_pauses_10s"] for v in live]
        pause_score = max(0.0, 1.0 - sum(pauses) / max(len(pauses), 1) / 3.0)
        return (self.W_ENERGY * energy_score + self.W_PACE * pace_score
                + self.W_PAUSES * pause_score)

    def _face_confidence(self):
        """0-1 from facial steadiness: low distress + eyes on camera."""
        total_states = sum(self.states.values()) or 1
        steady_share = self.face_confidence_frames / total_states
        away_penalty = min(1.0, sum(self.away_durations) / 30.0)
        distress_mean = sum(self.distress_zs) / max(len(self.distress_zs), 1)
        return max(0.0, min(1.0,
                     steady_share * 0.6 - 0.3 * away_penalty
                     - max(0.0, distress_mean) * 0.25 + 0.35))

    def report(self):
        def pct(score):
            return round(max(0, min(100, score)) * 100)

        prof = sum(self.expression_scores) / max(len(self.expression_scores), 1)
        distress_mean = sum(self.distress_zs) / max(len(self.distress_zs), 1)
        total_states = sum(self.states.values()) or 1
        smile_share = self.states["smile"] / total_states

        # charisma: warmth (smile) + professionalism + outfit presentation
        outfit_component = 0.5
        outfit_detail = None
        if self.outfit:
            gm = self.outfit.get("grooming") or {}
            outfit_component = (
                self.outfit["color_match"] / 100.0 * 0.45
                + self.outfit.get("formality", 60) / 100.0 * 0.30
                + (0.25 if gm.get("hair_tidy", True) else 0.05)
                + (0.0 if gm.get("shine_ratio", 0) > 0.10 else 0.0)
            )
            outfit_detail = {
                "color_match": self.outfit["color_match"],
                "formality": self.outfit.get("formality"),
                "hair_tidy": gm.get("hair_tidy"),
                "shine_ratio": gm.get("shine_ratio"),
                "skin_evenness": gm.get("skin_evenness"),
            }
        charisma = pct(0.30 + smile_share * 0.30 + max(0.0, prof) * 0.15
                       + outfit_component * 0.25)

        # confidence: voice tone + voice speed (60%) + face steadiness (40%)
        voice_conf = self._voice_confidence()
        face_conf = self._face_confidence()
        if voice_conf is not None:
            confidence_raw = voice_conf * 0.6 + face_conf * 0.4
            confidence_source = "voice+face"
        else:
            confidence_raw = face_conf
            confidence_source = "face-only (no microphone)"
        confidence = pct(confidence_raw)

        optimism = pct(0.6 + smile_share * 0.3 - max(0, distress_mean) * 0.2)
        report = {
            "charisma": min(charisma, 99),
            "confidence": min(confidence, 99),
            "confidence_source": confidence_source,
            "optimism": min(optimism, 99),
        }
        if voice_conf is not None:
            report["voice_metrics"] = {
                "energy_ratio": self.voice_states[-1].get("energy_ratio"),
                "pace_peaks_per_s": self.voice_states[-1].get("pace_peaks_per_s"),
                "recent_pauses_10s": self.voice_states[-1].get("recent_pauses_10s"),
            }
        if outfit_detail:
            report["outfit"] = outfit_detail
            report["outfit_color_match"] = self.outfit["color_match"]
            report["aura"] = {"label": self.outfit["aura"]["label"],
                              "score": self.outfit["aura"]["score"]}
        return report


class FeedbackEngine:
    """Event-triggered coaching with instant nudges + throttled tips."""

    def __init__(self):
        self.counts = {}
        self.last_tip_at = {}
        self.tips = []          # throttled, deep coaching tips
        self.nudges = []        # instant, unthrottled state-change feedback
        self.last_state = None
        self.last_away = False

    # ---- internal throttling -------------------------------------------

    # ---- internal throttling -------------------------------------------
    def _allow(self, key, t_s):
        if self.last_tip_at.get(key, -1e9) + COOLDOWN_S > t_s:
            return False
        self.counts[key] = self.counts.get(key, 0) + 1
        if self.counts[key] < REPEAT_THRESHOLD:
            return False
        self.counts[key] = 0
        self.last_tip_at[key] = t_s
        return True

    def _add_tip(self, t_ms, trigger, tip, signals):
        entry = {
            "t_ms": int(t_ms),
            "trigger": trigger,
            "severity": tip.get("severity", 0.5),
            "detected_signals": signals,
            "feedback_payload": {"nudge": tip["title"], "tip": tip["body"]},
        }
        if tip.get("positive"):
            entry["positive"] = True
        self.tips.append(entry)

    def _add_nudge(self, t_ms, kind, message, severity=0.5):
        self.nudges.append({
            "t_ms": int(t_ms), "kind": kind,
            "message": message, "severity": severity,
        })

    # ---- main event processing ------------------------------------------
    def process(self, event, t_s):
        etype, value = event["type"], event["value"]

        if etype == "expression_state":
            state = value.get("state")
            # INSTANT nudge on every state transition (real-time channel)
            if state != self.last_state and not value.get("calibrating"):
                if state == "distress":
                    self._add_nudge(event["t_ms"], "distress",
                                    "Strain showing - unclench jaw, lift brows, exhale", 0.8)
                elif state == "smile":
                    self._add_nudge(event["t_ms"], "smile",
                                    "Smiling - good, keep this for greetings and closings", 0.0)
                elif state == "neutral" and self.last_state == "smile":
                    self._add_nudge(event["t_ms"], "neutral",
                                    "Back to neutral - fine while listening, add a nod", 0.2)
                elif state == "neutral":
                    self._add_nudge(event["t_ms"], "neutral",
                                    "Neutral face - fine, but smile at your opening line", 0.2)
                self.last_state = state
            # THROTTLED deep tips (skip pose-gated frames with None channels)
            if value.get("distress") is None or value.get("neutral") is None:
                return
            if state == "distress" and not value.get("calibrating"):
                if self._allow("expr_distress", t_s):
                    self._add_tip(event["t_ms"], "strained_expression",
                                  EXPRESSION_TIPS["distress"], ["distress_%.2f" % value["distress"]])
            elif state == "neutral" and not value.get("calibrating"):
                if self._allow("expr_flat", t_s):
                    self._add_tip(event["t_ms"], "flat_expression",
                                  EXPRESSION_TIPS["flat"], ["neutral_%.2f" % value["neutral"]])

        elif etype == "expression_professionalism":
            top = value.get("top")
            if top in ("angry", "disgust") and value.get("score", 0) < -0.15 \
                    and not value.get("calibrating") and value.get("engine") != "mediapipe":
                if self._allow("expr_neg", t_s):
                    self._add_tip(event["t_ms"], "negative_expression",
                                  EXPRESSION_TIPS["anger"], ["expression_" + top])

        elif etype == "looking_away":
            dur = value.get("duration_s", 0)
            direction = value.get("direction", "right")
            # instant nudge even for short drifts
            self._add_nudge(event["t_ms"], "gaze",
                            "Eyes back to the camera - you drifted %s for %.1fs"
                            % (direction, dur), 0.5 if dur < 3 else 0.7)
            if self._allow("gaze_" + direction, t_s):
                self._add_tip(event["t_ms"], "gaze_off_camera",
                              GAZE_TIPS[direction],
                              ["looking_away_%.1fs" % dur])

        elif etype == "distress_alarm":
            self._add_nudge(event["t_ms"], "distress_alarm",
                            "DISTRESS HIGH - relax brows & jaw, take one slow breath",
                            1.0)

        elif etype == "distress_level":
            if value.get("z") is not None and value["z"] > 0.3 and not value.get("calibrating"):
                self._add_nudge(event["t_ms"], "distress",
                                "Stress signals up - slow one exhale, then answer", 0.8)
                if self._allow("distress", t_s):
                    self._add_tip(event["t_ms"], "distress_elevated",
                                  DISTRESS_TIP, ["distress_z_%.2f" % value["z"]])

    # ---- positive reinforcement when things go well ----------------------
    def reinforce(self, event, t_s):
        """Call periodically; rewards sustained good expression."""
        if event["type"] != "expression_state":
            return
        if event["value"].get("state") == "smile" and event["value"].get("smile") is not None:
            if self._allow("smile_hold", t_s):
                self._add_tip(event["t_ms"], "positive_expression",
                              EXPRESSION_TIPS["smile_hold"], ["smile_%.2f" % event["value"]["smile"]])

    def outfit_feedback(self, outfit, t_ms):
        if outfit is None:
            return []
        cm = outfit["color_match"]
        formality = outfit.get("formality", 60)
        entries = []

        def mk(tip, trigger):
            entry = {
                "t_ms": int(t_ms), "trigger": trigger,
                "severity": tip.get("severity", 0.5),
                "detected_signals": ["outfit_color_match_%d" % cm,
                                     "outfit_formality_%d" % formality],
                "feedback_payload": {"nudge": tip["title"], "tip": tip["body"]},
            }
            if tip.get("positive"):
                entry["positive"] = True
            entries.append(entry)

        # --- color ---
        if cm >= 75:
            mk(OUTFIT_TIPS["good"], "outfit_color")
        elif cm >= 60 and outfit["neutral_share"] > 0.9:
            mk(OUTFIT_TIPS["plain"], "outfit_color")
        else:
            mk(OUTFIT_TIPS["clash"], "outfit_color")

        # --- formality / casual detection ---
        casual = outfit.get("casual_detected")
        garment = (outfit.get("garment") or {}).get("garment")
        garment_label = (outfit.get("garment") or {}).get("label")

        # --- positioning guard: face too close = torso not judgeable ---
        # When garment AND neckline are both unknown, the framing is wrong;
        # a positioning tip is far more useful than guesses from a 2-px crop.
        if outfit.get("torso_quality") == "partial" and casual is None \
                and not garment:
            mk(POSITIONING_TIP, "outfit_positioning")

        # Professional-rule: a professional garment (long-sleeve shirt/blazer/
        # vest) detected -> positive tip. Otherwise (t-shirt, tank, unknown)
        # -> ask to switch to professional.
        named = {("tshirt", "t-shirt"), ("tank", "sling/tank top"),
                 ("shirt", "long-sleeve shirt"), ("outwear", "blazer/jacket"),
                 ("vest", "vest/waistcoat")}
        garment_label = (outfit.get("garment") or {}).get("label") or garment
        if casual and garment == "tank":
            mk({"title": "Tank top detected - not interview-appropriate",
                "body": "A tank top reads far too casual for any interview. "
                        "Change into a collared shirt - a button-up in white or "
                        "light blue is the safest interview choice.",
                "severity": 0.9}, "outfit_casual")
        elif casual and garment in ("tshirt", "tank"):
            mk({"title": "%s detected - switch to a professional outfit"
                         % dict(named).get(garment, "t-shirt"),
                "body": "A t-shirt reads casual on camera. Change into a collared "
                        "shirt (button-up in white or light blue) - a blazer "
                        "over it instantly reads 'hired'. If no formal wear is "
                        "available, a plain dark crew-neck with a structured "
                        "jacket is the closest acceptable alternative.",
                "severity": 0.8}, "outfit_casual")
        elif casual:
            mk({"title": "Switch to a professional collared shirt",
                "body": "No professional garment (collared shirt, blazer, or "
                        "vest) was detected. For interviews wear a collared "
                        "shirt - a button-up in white or light blue is the "
                        "safest choice; a blazer over anything instantly "
                        "reads 'hired'.",
                "severity": 0.8}, "outfit_casual")
        elif garment in ("shirt", "outwear", "vest"):
            mk({"title": "Smart choice: %s detected" % garment_label,
                "body": "Your %s reads professional on camera. Keep the neckline "
                        "tidy and pair with neutral tones for a polished look."
                        % garment_label,
                "severity": 0.0, "positive": True}, "outfit_garment_positive")
        elif formality < 55:
            mk(FORMALITY_TIPS["underdressed"], "outfit_formality")
        elif formality >= 88:
            mk(FORMALITY_TIPS["overdressed"], "outfit_formality")
        else:
            mk(FORMALITY_TIPS["well_formal"], "outfit_formality")

        # --- aura ---
        aura_title, aura_body, aura_sev, aura_pos = AURA_NOTES[outfit["aura"]["label"]]
        mk({"title": aura_title, "body": aura_body, "severity": aura_sev,
            "positive": aura_pos}, "outfit_aura")

        # --- brightness / saturation ---
        if outfit["brightness_mean"] < 80:
            mk(OUTFIT_TIPS["dark"], "outfit_brightness")
        elif outfit["saturation_mean"] > 90:
            mk(OUTFIT_TIPS["bold"], "outfit_saturation")

        # --- grooming: haircut, makeup/skin, tidiness ---
        gm = outfit.get("grooming") or {}
        grooming_issues = []
        if gm and gm.get("hair_tidy") is False:
            mk(GROOMING_TIPS["hair"], "grooming_hair")
            grooming_issues.append("hair")
        if gm.get("shine_ratio") is not None and gm["shine_ratio"] > 0.10:
            mk(GROOMING_TIPS["skin_shine"], "grooming_skin_shine")
            grooming_issues.append("shine")
        if gm.get("skin_evenness") is not None and gm["skin_evenness"] < 0.55:
            mk(GROOMING_TIPS["skin_uneven"], "grooming_skin_even")
            grooming_issues.append("evenness")
        if gm and not grooming_issues:
            mk(GROOMING_TIPS["good_grooming"], "grooming_positive")
        return entries
