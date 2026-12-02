import json
import unittest
from unittest.mock import patch

from src.agent import build_agent, format_observations


class ComponentDialogueTests(unittest.TestCase):
    def setUp(self):
        self.graph = build_agent()
        self.llm = self.enterContext(patch("src.agent.llm"))

    def turn(self, message, observations=(), thread="case", **device):
        extracted = [{"field": field, "value": value, "quote": quote}
                     for field, value, quote in observations]
        self.llm.invoke.return_value.content = json.dumps({"observations": extracted})
        config = {"configurable": {"thread_id": thread}}
        return self.graph.invoke({"message": message, **device}, config)

    def test_water_hypotheses_without_error_code(self):
        scenarios = [
            ("Pompa pracuje. Woda płynie normalnie, ale cykl się przerywa.",
             [("pump_audible", "tak", "Pompa pracuje"), ("water_flow", "normalnie", "płynie normalnie."),
              ("cycle_error", "tak", "cykl się przerywa")], "water_measurement"),
            ("Pompa milczy i woda nie leci.",
             [("pump_audible", "nie", "Pompa milczy"), ("water_flow", "wcale", "woda nie leci")],
             "water_pump_silent"),
            ("Po wymianie filtra pompa jest głośna.",
             [("air_trigger", "tak", "Po wymianie filtra"), ("pump_loud", "tak", "pompa jest głośna")],
             "water_air")]
        for message, observations, expected in scenarios:
            with self.subTest(expected):
                result = self.turn(message, observations, thread=expected)
                self.assertEqual([r["id"] for r in result["candidates"]], [expected])
                self.assertGreaterEqual(len(format_observations(result)), len(observations))
                self.assertIn("Serwis:", result["answer"])
                self.assertIsNone(result["pending_question"])

    def test_trickle_and_unknown_history(self):
        first = self.turn("Pompa działa. Woda ledwie kapie.",
                          [("pump_audible", "tak", "Pompa działa"), ("water_flow", "kroplami", "ledwie kapie")])
        self.assertEqual(first["pending_question"], "air_trigger")
        second = self.turn("nie wiem")
        self.assertEqual(second["candidates"][0]["id"], "water_restricted")
        self.assertIsNone(second["pending_question"])

    def test_watery_drink_after_ambiguous_opening(self):
        state = self.turn("Ekspres się płucze, nie ma żadnych wycieków, nie robi kawy.",
                          brand="Saeco", model="Gran Aroma")
        self.assertEqual(state["pending_question"], "coffee_output")
        state = self.turn("Robi kawę ale leci praktycznie woda, lekko zabarwiona kawą.")
        self.assertEqual(state["pending_question"], "scant_puck")
        state = self.turn("tak")
        self.assertEqual(state["pending_question"], "grinder_audible")
        state = self.turn("tak")
        self.assertEqual([r["id"] for r in state["candidates"]], ["grinder_chute_damage"])

    def test_filling_prompt_with_audible_pump(self):
        for flow, expected in [("normalnie", "water_measurement"), ("słabo", "water_restricted")]:
            state = self.turn("Ekspres się nie chce napełnić. Mówi aby napełnić układ.",
                              brand="Saeco", model="gran aroma", thread=flow)
            self.assertEqual(state["pending_question"], "pump_audible")
            state = self.turn("tak", thread=flow)
            self.assertEqual(state["pending_question"], "water_flow")
            self.assertIn("przepływomierz", state["answer"])
            state = self.turn(flow, thread=flow)
            if flow == "słabo":
                self.assertEqual(state["pending_question"], "air_trigger")
                state = self.turn("nie", thread=flow)
            self.assertEqual(state["candidates"][0]["id"], expected)

    def test_rinse_drops_and_normal_hot_water(self):
        state = self.turn("Ekspres pracuje ale przy płukaniu leci kilka kropel w nierównych odstępach czasu",
                          [("pump_audible", "tak", "Ekspres pracuje")], brand="Saeco", model="GranAroma")
        self.assertEqual(state["pending_question"], "pump_audible")
        state = self.turn("tak")
        self.assertEqual(state["pending_question"], "hot_water_affected")
        state = self.turn("nie")
        self.assertIsNone(state["pending_question"])
        self.assertIn("sito zaparzacza", state["answer"])

    def test_fill_message_supersedes_generic_location_question(self):
        state = self.turn("Przy płukaniu ekspres mówi aby napełnić układ. Z wylewki leci minimalnie.",
                          [("water_flow", "słabo", "Z wylewki leci minimalnie")],
                          brand="Saeco", model="GranAroma", pending_question="leak_location")
        self.assertEqual(state["component_domain"], "water")
        self.assertEqual(state["component_facts"]["water_flow"], "słabo")
        self.assertEqual(state["pending_question"], "pump_audible")

    def test_grinder_cases(self):
        scenarios = [
            ("Młynek mieli. Sucha kawa rozsypuje się w środku.",
             [("grinder_audible", "tak", "Młynek mieli"), ("loose_grounds", "tak", "Sucha kawa rozsypuje się w środku")],
             "grinder_chute_damage"),
            ("Młynek pracuje, kawa zalega w kanale.",
             [("grinder_audible", "tak", "Młynek pracuje"), ("chute_blocked", "tak", "kawa zalega w kanale")],
             "grinder_chute_blocked"),
            ("Młynek nie wydaje dźwięku.", [("grinder_audible", "nie", "Młynek nie wydaje dźwięku")],
             "grinder_silent"),
            ("Młynek próbuje ruszyć i staje. Wpadł kamyk.",
             [("grinder_abnormal", "tak", "próbuje ruszyć i staje"), ("foreign_body", "tak", "Wpadł kamyk")],
             "grinder_stalled")]
        for message, observations, expected in scenarios:
            with self.subTest(expected):
                result = self.turn(message, observations, expected, brand="Saeco", model="GranAroma")
                self.assertEqual(result["candidates"][0]["id"], expected)

    def test_granaroma_trace_delivery_then_scant_puck(self):
        state = self.turn("Ekspres mieli, ale do zaparzacza trafiają tylko okruszki.",
                          [("grounds_delivered", "nie", "tylko okruszki")],
                          brand="saeco", model="gran aroma")
        self.assertEqual(state["component_facts"]["grounds_delivered"], "śladowo")
        self.assertEqual(state["pending_question"], "scant_puck")
        state = self.turn("Prawie nic. Kawa jest bardzo słaba.",
                          [("scant_puck", "tak", "Prawie nic"), ("weak_coffee", "tak", "bardzo słaba")])
        self.assertEqual([r["id"] for r in state["candidates"]], ["grinder_chute_damage"])
        self.assertIn("wsypka", state["answer"])
        self.assertIsNone(state["pending_question"])

    def test_trace_delivery_alone_does_not_confirm_damage_or_blockage(self):
        self.turn("Młynek mieli, ale do zaparzacza trafia mało kawy.", brand="Saeco", model="GranAroma")
        state = self.turn("nie wiem")
        self.assertFalse(state["candidates"])
        self.assertEqual(state["pending_question"], "chute_blocked")
        state = self.turn("tak")
        self.assertEqual([r["id"] for r in state["candidates"]], ["grinder_chute_blocked"])

    def test_missing_grounds_do_not_imply_silent_grinder_or_blocked_chute(self):
        state = self.turn("ekspres mieli kawę, ale nie leci nic do zaparzacza",
                          [("grinder_audible", "nie", "nie leci nic do zaparzacza"),
                           ("chute_blocked", "tak", "nie leci nic do zaparzacza")],
                          brand="saeco", model="gran aroma")
        self.assertEqual(state["component_facts"], {"grinder_audible": "tak", "grounds_delivered": "nie"})
        self.assertEqual(state["pending_question"], "scant_puck")
        self.assertFalse(state["candidates"])

    def test_negative_answer_and_conflicting_report(self):
        first = self.turn("Młynek nie mieli", brand="Philips")
        self.assertEqual(first["pending_question"], "grinder_audible")
        second = self.turn("nie")
        self.assertEqual(second["component_facts"], {"grinder_audible": "nie"})
        third = self.turn("Słyszę młynek", [("grinder_audible", "tak", "Słyszę młynek")])
        self.assertEqual(third["component_conflicts"], ["grinder_audible"])
        self.assertFalse(third["candidates"])
        final = self.turn("tak")
        self.assertEqual(final["component_facts"]["grinder_audible"], "tak")
        self.assertEqual(final["component_conflicts"], [])

    def test_code_and_group_scope(self):
        saeco = self.turn("Błąd 05", brand="Saeco Gran Aroma")
        self.assertIn("powietrze", saeco["answer"])
        other = self.turn("Pompa milczy, błąd 05", thread="other", brand="Jura")
        self.assertNotIn("granaroma_05", other["component_facts"])
        reply = self.turn("Młynek pracuje, kawa zalega w kanale.",
                          [("grinder_audible", "tak", "Młynek pracuje"), ("chute_blocked", "tak", "zalega w kanale")],
                          thread="group", brand="Philips")
        self.assertEqual(reply["pending_question"], "removable_group")
        reply = self.turn("tak", thread="group")
        self.assertEqual(reply["candidates"][0]["id"], "grinder_chute_blocked")

    def test_flooding_and_missing_evidence(self):
        result = self.turn("Do młynka dostała się woda", [("wet_grinder", "tak", "dostała się woda"),
                           ("grinder_abnormal", "tak", "obcy cytat")], brand="Saeco")
        self.assertIn("odłącz zasilanie", result["answer"])
        self.assertNotIn("grinder_abnormal", result["component_facts"])
        self.assertFalse(result["candidates"])
