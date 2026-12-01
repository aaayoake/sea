from dataclasses import replace
import unittest

from prepare_esconv import (
    InteractionSignals,
    build_seeker_persona_prompt,
    estimate_interaction_signals,
    generate_seeker_persona,
    update_seeker_state,
)


class SeekerPersonaTests(unittest.TestCase):
    def test_persona_is_reproducible_and_uses_esconv_intensity(self):
        scenario = {
            "problem_type": "job crisis",
            "emotion_type": "anxiety",
            "situation": "I am worried about returning to work.",
            "survey_score": {"seeker": {"initial_emotion_intensity": "4"}},
        }

        first = generate_seeker_persona(scenario, seed=7)
        second = generate_seeker_persona(scenario, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(first.initial_emotion_intensity, 4)
        self.assertEqual(first.initial_state.distress, 0.8)
        self.assertEqual(first.initial_state.perceived_responsiveness, 0.5)
        self.assertIn(first.disclosure_openness, ("Guarded", "Selective", "Open"))
        self.assertIn(first.assertiveness, ("Passive", "Situational", "Direct"))
        self.assertIn(first.interpersonal_trust, ("Skeptical", "Cautious", "Trusting"))
        self.assertIn(first.emotional_reactivity, ("Steady", "Moderate", "Reactive"))
        self.assertIn(first.verbosity, ("brief", "moderate", "elaborate"))

    def test_prompt_includes_scenario_traits_and_reactive_state_guidance(self):
        persona = generate_seeker_persona(
            {
                "problem": "work",
                "emotion": "anxiety",
                "situation": "A change at work feels uncertain.",
                "initial_emotion_intensity": 4,
            },
            seed=7,
        )

        prompt = build_seeker_persona_prompt(persona)

        self.assertIn("Problem Category: work", prompt)
        self.assertIn("Primary Emotion: anxiety", prompt)
        self.assertIn("Initial emotion intensity: 4/5", prompt)
        self.assertIn("A change at work feels uncertain.", prompt)
        self.assertIn("disclosure openness is", prompt)
        self.assertIn("perceived responsiveness=", prompt)
        self.assertIn("disclosure readiness=", prompt)

    def test_pacing_rules_are_opt_in_and_add_disclosure_guidance(self):
        persona = generate_seeker_persona(
            {
                "problem": "work",
                "situation": "A change at work feels uncertain.",
            },
            seed=7,
        )

        baseline_prompt = build_seeker_persona_prompt(persona)
        paced_prompt = build_seeker_persona_prompt(
            persona, include_pacing_rules=True
        )

        self.assertNotIn("Conversation pacing:", baseline_prompt)
        self.assertIn("Conversation pacing:", paced_prompt)
        self.assertIn("do not use a standalone greeting", paced_prompt)
        self.assertIn("answer directly", paced_prompt)
        self.assertIn("gently push back", paced_prompt)

    def test_rejects_out_of_range_emotion_intensity(self):
        with self.assertRaisesRegex(ValueError, "between 1 and 5"):
            generate_seeker_persona(
                {
                    "problem": "work",
                    "situation": "A work issue.",
                    "initial_emotion_intensity": 6,
                },
                seed=1,
            )

    def test_interaction_signals_drive_bounded_state_updates(self):
        persona = generate_seeker_persona(
            {
                "problem": "work",
                "situation": "My manager changed my schedule.",
                "initial_emotion_intensity": 4,
            },
            seed=7,
        )
        initial = persona.initial_state
        unchanged = update_seeker_state(
            persona,
            initial,
            InteractionSignals(0, 0, 0, 0),
        )
        signals = estimate_interaction_signals(
            "That sounds hard. You should talk to your manager.",
            "My manager changed my schedule.",
        )
        self.assertEqual(unchanged, initial)
        self.assertGreater(signals.validation, 0)
        self.assertGreater(signals.relevance, 0)
        self.assertGreater(signals.pressure, 0)

        improved = update_seeker_state(
            persona,
            initial,
            InteractionSignals(1, 1, 0, 0),
        )
        worsened = update_seeker_state(
            persona,
            initial,
            InteractionSignals(0, 0, 1, 1),
        )
        steady_state = update_seeker_state(
            replace(persona, emotional_reactivity="Steady"),
            initial,
            InteractionSignals(0, 0, 1, 1),
        )
        reactive_state = update_seeker_state(
            replace(persona, emotional_reactivity="Reactive"),
            initial,
            InteractionSignals(0, 0, 1, 1),
        )
        self.assertGreater(improved.perceived_responsiveness, initial.perceived_responsiveness)
        self.assertLess(improved.distress, initial.distress)
        self.assertGreater(worsened.frustration, initial.frustration)
        self.assertGreater(worsened.distress, initial.distress)
        self.assertGreater(reactive_state.distress, steady_state.distress)
        for state in (improved, worsened):
            for value in (
                state.distress,
                state.perceived_responsiveness,
                state.disclosure_readiness,
                state.frustration,
            ):
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 1)


if __name__ == "__main__":
    unittest.main()
