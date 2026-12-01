"""Prepare the saved model's nine pre-race inputs from the Milestone 1 data."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from .inference import INPUT_RANGES, INTEGER_INPUTS, bundle
from .intent_classifier import ROOT


DATA = ROOT / "Data"
FEATURES = tuple(INPUT_RANGES)
MODEL_YEARS = (2003, 2024)
FORM_FEATURES = ("recent_podium_rate", "recent_avg_finish", "past_races_used")


@dataclass(frozen=True)
class RaceInputs:
    values: dict
    race_date: str | None
    circuit_id: int | None
    actual_finish: dict | None
    recorded_entry: bool


class FeatureHistory:
    def __init__(self, data_folder=DATA):
        def read(name, columns):
            return pd.read_csv(data_folder / f"{name}.csv", usecols=columns, na_values=[r"\N"])

        races = read("races", ["raceId", "year", "round", "date", "circuitId"])
        self.races = races.set_index("raceId")
        results = read("results", ["resultId", "raceId", "driverId", "constructorId",
                                   "grid", "positionOrder", "position", "statusId"])
        results["grid_for_analysis"] = results["grid"].where(results["grid"].gt(0))
        # Same complete-row duplicate rule as Milestone 1 for earlier appearances.
        chosen = results.assign(grid_priority=results["grid_for_analysis"].fillna(np.inf))
        chosen = chosen.sort_values(["raceId", "driverId", "positionOrder", "grid_priority", "resultId"])
        chosen = chosen.drop_duplicates(["raceId", "driverId"]).merge(
            races[["raceId", "date"]], on="raceId", validate="many_to_one")
        self.history = {
            int(driver_id): group.sort_values(["date", "raceId"])
            for driver_id, group in chosen.groupby("driverId")
        }
        self.results = chosen.set_index(["raceId", "driverId"])
        self.status = read("status", ["statusId", "status"]).set_index("statusId")["status"]
        self.qualifying = read("qualifying", ["raceId", "driverId", "position"]).set_index(
            ["raceId", "driverId"], verify_integrity=True)["position"]
        self.standings = {
            label: read(f"{label}_standings", ["raceId", identifier, "points", "position"])
            .set_index(["raceId", identifier], verify_integrity=True)
            for label, identifier in (("driver", "driverId"), ("constructor", "constructorId"))
        }
        self.race_order = {
            int(year): group.sort_values("round")
            for year, group in races[races["raceId"].isin(results["raceId"])].groupby("year")
        }
        self.repeated = set(results.loc[results.duplicated(["raceId", "driverId"], keep=False),
                                        ["raceId", "driverId"]].itertuples(index=False, name=None))

    def race_inputs(self, driver_id, race_id, graph_entry=None):
        values = dict.fromkeys(FEATURES)
        if race_id not in self.races.index:
            return RaceInputs(values, None, None, None, False)

        race = self.races.loc[race_id]
        key = (race_id, driver_id)
        result = self.results.loc[key] if key in self.results.index else None
        graph_entry = graph_entry or {}
        actual = None
        if result is not None:
            actual = {"position": present(result["position"]),
                      "status": self.status.loc[result["statusId"]]}

        # Old repeated entries need an outcome-based tie-break in the archive.
        # Never use that tie-break to choose inputs for the race being predicted.
        if key in self.repeated:
            return RaceInputs(values, race["date"], int(race["circuitId"]), actual, True)

        local_grid = present(result["grid_for_analysis"]) if result is not None else None
        local_team = int(result["constructorId"]) if result is not None else None
        graph_grid = graph_entry.get("grid")
        values["grid_for_analysis"] = present(graph_grid) if graph_grid and graph_grid > 0 else local_grid
        values["qualifying_position"] = present(graph_entry.get("qualifying_position"))
        if values["qualifying_position"] is None:
            values["qualifying_position"] = present(self.qualifying.get(key))
        constructor_id = graph_entry.get("constructor_id")
        if constructor_id is None:
            constructor_id = local_team
        recorded_entry = result is not None or bool(graph_entry) or key in self.qualifying.index

        driver = self.history.get(driver_id)
        earlier = None if driver is None else driver.loc[driver["date"].lt(race["date"])].tail(5)
        values["past_races_used"] = len(earlier) if earlier is not None else 0
        if values["past_races_used"]:
            values["recent_podium_rate"] = float(earlier["positionOrder"].le(3).mean() * 100)
            values["recent_avg_finish"] = float(earlier["positionOrder"].mean())

        season = self.race_order.get(int(race["year"]))
        earlier_rounds = None if season is None else season.loc[
            season["round"].lt(race["round"]) & season["date"].lt(race["date"])]
        previous = None if earlier_rounds is None or earlier_rounds.empty else int(earlier_rounds.iloc[-1]["raceId"])
        for label, identifier in (("driver", driver_id), ("constructor", constructor_id)):
            points = f"{label}_points_before_race"
            rank = f"{label}_standing_before_race"
            standing_key = (previous, identifier)
            table = self.standings[label]
            if previous is None and race["round"] == 1:
                values[points] = 0.0
            elif standing_key in table.index:
                row = table.loc[standing_key]
                values[points], values[rank] = present(row["points"]), present(row["position"])

        return RaceInputs(values, race["date"], int(race["circuitId"]), actual, recorded_entry)

    def shap_training_sample(self):
        # Match the notebook's modeling row order before its seeded sample.
        order = self.results.reset_index().merge(
            self.races[["year"]], left_on="raceId", right_index=True, validate="many_to_one")
        sample = (order.loc[order["year"].between(2003, 2018)]
                  .sort_values(["date", "raceId", "driverId"])
                  .sample(n=50, random_state=42))
        return pd.DataFrame(
            [self.race_inputs(driver, race).values
             for race, driver in sample[["raceId", "driverId"]].itertuples(index=False, name=None)],
            columns=FEATURES, dtype=float)


def present(value):
    return None if pd.isna(value) else float(value)


@lru_cache(maxsize=1)
def feature_history():
    return FeatureHistory()


def prediction_defaults():
    imputer = bundle["pipeline"].named_steps["preprocess"].named_transformers_["numeric"].named_steps["fill"]
    return {
        feature: int(round(value)) if feature in INTEGER_INPUTS else float(value)
        for feature, value in zip(bundle["numeric_features"], imputer.statistics_, strict=True)
    }
