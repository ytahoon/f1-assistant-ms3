import unittest
from unittest.mock import patch

from src.ask_f1 import ask, write_podium_answer
from src.entities import EntityCatalog, EntitySession, PODIUM_INTENT


class EntityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = EntityCatalog()

    def setUp(self):
        self.session = EntitySession(self.catalog)

    def turn(self, question):
        return self.session.turn(question)

    def test_driver_full_name_surname_and_accent(self):
        for spelling, name, driver_id in (
            ("Charles Leclerc", "Charles Leclerc", 844),
            ("leclerc", "Charles Leclerc", 844),
            ("Sergio Perez", "Sergio Pérez", 815),
        ):
            with self.subTest(spelling=spelling):
                answer = self.turn(f"How many podiums did {spelling} get in 2022?")
                self.assertEqual((answer.status, answer.intent), ("ready", PODIUM_INTENT))
                self.assertEqual(answer.entities["drivers"], [{"id": driver_id, "name": name}])
                self.assertEqual(answer.entities["season"], 2022)

    def test_replace_only_the_season_or_the_driver(self):
        first = self.turn("How many podiums did Leclerc get in 2022?")
        second = self.turn("And in 2023?")
        third = self.turn("What about Norris?")
        self.assertEqual((second.status, second.intent), ("ready", first.intent))
        self.assertEqual(second.entities["drivers"], first.entities["drivers"])
        self.assertEqual(second.entities["season"], 2023)
        self.assertEqual(third.entities["season"], 2023)
        self.assertEqual(third.entities["drivers"][0]["name"], "Lando Norris")
        self.assertEqual(third.cache, third.entities)

    def test_unknown_followup_cannot_reuse_the_old_driver(self):
        self.turn("How many podiums did Leclerc get in 2022?")
        answer = self.turn("What about Dan Fictitious?")
        self.assertEqual(answer.status, "clarify")
        self.assertNotIn("drivers", answer.entities)
        self.assertEqual(answer.cache["drivers"][0]["name"], "Charles Leclerc")

    def test_ambiguous_driver_and_clarification_retain_year(self):
        result = self.turn("How many podiums did Schumacher get in 2004?")
        self.assertEqual(result.status, "clarify")
        for driver in ("Michael Schumacher", "Mick Schumacher", "Ralf Schumacher"):
            self.assertIn(driver, result.message)
        self.assertEqual(result.entities, {"season": 2004})
        clarified = self.turn("Michael Schumacher")
        self.assertEqual(clarified.status, "ready")
        self.assertEqual(clarified.entities["drivers"][0]["id"], 30)
        self.assertEqual(clarified.entities["season"], 2004)

    def test_missing_season_and_missing_driver_clarifications(self):
        first = self.turn("How many podiums did Charles Leclerc get?")
        self.assertEqual(first.status, "clarify")
        self.assertIn("Which season", first.message)
        self.assertEqual(self.turn("2022").entities["season"], 2022)
        self.session = EntitySession(self.catalog)
        self.assertIn("Which driver", self.turn("How many podiums in 2022?").message)
        self.assertEqual(self.turn("Leclerc").entities["drivers"][0]["id"], 844)

    def test_constructor_alias_and_followup_after_out_of_scope(self):
        first = self.turn("How many Grand Prix points did redbull earn in 2022?")
        missed = self.turn("Who will win the football World Cup?")
        followup = self.turn("And in 2023?")
        amg = self.turn("What about mercedes amg?")
        self.assertEqual(first.entities["constructor"], {"id": 9, "name": "Red Bull"})
        self.assertEqual(missed.status, "out_of_scope")
        self.assertEqual(missed.cache, first.cache)
        self.assertEqual(followup.entities["constructor"], first.entities["constructor"])
        self.assertEqual(followup.entities["season"], 2023)
        self.assertEqual(amg.entities["constructor"], {"id": 131, "name": "Mercedes"})
        self.assertEqual(amg.entities["season"], 2023)

    def test_circuit_name_city_and_year_cutoff(self):
        a = self.turn("How many wins did Fernando Alonso have at Budapest before 2014?")
        b = self.turn("How many wins did Fernando Alonso have at Hungaroring through 2013?")
        self.assertEqual(a.status, "ready")
        self.assertEqual(a.entities, b.entities)
        self.assertEqual(a.entities["circuit"]["id"], 11)
        self.assertEqual(a.entities["year_to"], 2013)

    def test_two_driver_order_and_constructor_word_collision(self):
        result = self.turn("At McLaren in 2022, how often did Norris beat Ricciardo and vice versa?")
        self.assertEqual(result.status, "ready")
        self.assertEqual([d["id"] for d in result.entities["drivers"]], [846, 817])
        self.assertEqual(result.entities["constructor"]["name"], "McLaren")

    def test_year_range_and_reversed_years(self):
        question = "At Ferrari from {start} through {end}, did Massa or Alonso finish in front more often?"
        result = self.turn(question.format(start=2010, end=2013))
        self.assertEqual(result.status, "ready")
        self.assertEqual((result.entities["year_from"], result.entities["year_to"]), (2010, 2013))
        reversed_range = self.turn(question.format(start=2013, end=2010))
        self.assertEqual(reversed_range.status, "clarify")
        self.assertIn("start year", reversed_range.message)

    def test_grand_prix_abbreviation_and_race_without_matching_year(self):
        full = self.turn("Who stood on the podium at the 2022 Monaco Grand Prix?")
        short = self.turn("Who stood on the podium at the 2022 Monaco GP?")
        self.assertEqual(full.status, "ready")
        self.assertEqual(full.entities, short.entities)
        self.assertEqual(short.entities["race_id"], 1080)
        empty = self.turn("Who made the podium at the French Grand Prix in 2023?")
        self.assertEqual(empty.status, "ready")
        self.assertEqual(empty.entities["race"]["name"], "French Grand Prix")
        self.assertNotIn("race_id", empty.entities)

    def test_two_races_at_same_circuit_require_event_name(self):
        result = self.turn("Who was on the podium at the Grand Prix at Silverstone in 2020?")
        self.assertEqual(result.status, "clarify")
        self.assertIn("70th Anniversary Grand Prix", result.message)
        self.assertIn("British Grand Prix", result.message)
        result = self.turn("British GP")
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.entities["resolved_race_name"], "British Grand Prix")
        self.assertEqual(result.entities["season"], 2020)

    def test_prediction_inputs_extract_race_year_and_hypothetical_rank(self):
        grid = self.turn(
            "Suppose Lewis Hamilton starts fifth at the 2021 British GP. What is his chance of a podium?")
        self.assertEqual(grid.status, "ready")
        self.assertEqual(grid.entities["grid"], 5)
        quali = self.turn(
            "Give me a pre-race podium estimate for Leclerc at the 2022 Monaco GP, assuming he qualifies second.")
        self.assertEqual(quali.status, "ready")
        self.assertEqual(quali.entities["qualifying_position"], 2)


class PodiumFlowTests(unittest.TestCase):
    question = "How many podiums did Leclerc get in 2022?"
    row = {"driver": "Charles Leclerc", "season": 2022, "podiums": 11}

    def test_query_gets_only_resolved_id_and_season(self):
        with patch("src.ask_f1.podium_row", return_value=self.row) as lookup, patch(
            "src.ask_f1.write_podium_answer", return_value=("Grounded answer.", "test")
        ) as writer:
            result = ask(EntitySession(), self.question)
        self.assertEqual(result["query_parameters"], {"driver_id": 844, "season": 2022})
        self.assertEqual(result["status"], "answered")
        self.assertEqual(lookup.call_args.kwargs["driver_id"], 844)
        self.assertEqual(lookup.call_args.kwargs["season"], 2022)
        writer.assert_called_once_with(self.question, self.row)

    def test_ambiguous_question_stops_before_retrieval(self):
        with patch("src.ask_f1.podium_row") as lookup:
            answer = ask(EntitySession(), "How many podiums did Schumacher get in 2004?")
        self.assertEqual(answer["status"], "clarify")
        lookup.assert_not_called()

    def test_empty_result_stops_before_chat(self):
        with patch("src.ask_f1.podium_row", return_value=None), patch(
            "src.ask_f1.write_podium_answer"
        ) as writer:
            answer = ask(EntitySession(), self.question)
        self.assertEqual(answer["status"], "no_data")
        self.assertEqual(answer["rows"], [])
        writer.assert_not_called()

    def test_correct_model_answer_and_fallback_for_wrong_number(self):
        for number in (11, 12):
            model_text = f"Charles Leclerc earned {number} Grand Prix podiums in 2022."
            response = {"choices": [{"message": {"content": model_text}}]}
            with patch("src.ask_f1.load_dotenv"), patch.dict(
                "os.environ", {"OPENROUTER_API_KEY": "fixture"}
            ), patch("src.ask_f1.request_model", return_value=response):
                answer, source = write_podium_answer(self.question, self.row)
            self.assertIn("11 Grand Prix podiums", answer)
            self.assertEqual(source == "retrieved_rows", number != 11)


if __name__ == "__main__":
    unittest.main()
