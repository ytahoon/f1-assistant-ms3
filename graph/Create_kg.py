import csv
from datetime import date
from itertools import islice
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"

# File, node label, unique key, properties, outgoing parent links.
# Each parent link specifies the relationship, target label, and source/target key.
RACE = ("FOR_RACE", "Race", "raceId")
DRIVER = ("BY_DRIVER", "Driver", "driverId")
TEAM = ("FOR_CONSTRUCTOR", "Constructor", "constructorId")
TABLES = [
    ("drivers", "Driver", "driverId",
     "driverId driverRef number code forename surname dob nationality", []),
    ("constructors", "Constructor", "constructorId",
     "constructorId constructorRef constructor_name constructor_nationality", []),
    ("circuits", "Circuit", "circuitId",
     "circuitId circuitRef circuit_name circuit_loc circuit_country lat lng alt", []),
    ("seasons", "Season", "year", "year", []),
    ("status", "Status", "statusId", "statusId status", []),
    ("races", "Race", "raceId", "raceId year round name date time",
     [("AT_CIRCUIT", "Circuit", "circuitId"), ("IN_SEASON", "Season", "year")]),
    ("results", "Result", "resultId",
     "resultId number grid position positionText positionOrder points laps time "
     "milliseconds fastestLap rank fastestLapTime fastestLapSpeed",
     [RACE, DRIVER, TEAM, ("HAS_STATUS", "Status", "statusId")]),
    ("qualifying", "Qualifying", "qualifyId", "qualifyId number position q1 q2 q3",
     [RACE, DRIVER, TEAM]),
    ("pit_stops", "PitStop", "eventId", "eventId stop lap time duration milliseconds",
     [RACE, DRIVER]),
]
CSV_NAMES = {
    "constructor_name": "name", "constructor_nationality": "nationality",
    "circuit_name": "name", "circuit_loc": "location", "circuit_country": "country",
}
INTEGERS = set(("driverId constructorId circuitId statusId raceId resultId qualifyId "
                "year round number grid position positionOrder laps milliseconds "
                "fastestLap rank stop lap alt").split())
FLOATS = {"points", "lat", "lng", "fastestLapSpeed"}


def config(path=ROOT / "config.txt"):
    settings = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            key, value = line.split("=", 1)
            settings[key.strip()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if not settings.get(key):
            raise ValueError(f"Missing {key} in config.txt")
    return settings


def convert(field, value):
    if field in INTEGERS:
        return int(value)
    if field in FLOATS:
        return float(value)
    if field in {"dob", "date"}:
        return date.fromisoformat(value)
    return value


def records(reader, fields, key, links):
    for row in reader:
        try:
            props = {}
            parents = {fk: int(row[fk]) for _, _, fk in links}
            for field in fields.split():
                if field == "eventId":
                    props[field] = f"{parents['raceId']}:{parents['driverId']}:{int(row['stop'])}"
                    continue
                value = row[CSV_NAMES.get(field, field)]
                if value not in ("", "\\N", None):
                    props[field] = convert(field, value)
            yield {"id": props[key], "props": props, "parents": parents}
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"Invalid data on CSV line {reader.line_num}: {error}") from error


def write_batch(tx, query, rows):
    written = tx.run(query, rows=rows).single()["written"]
    if written != len(rows):
        raise ValueError("A referenced parent is missing. This batch was rolled back.")


def load_table(session, filename, label, key, fields, links):
    clauses = ["UNWIND $rows AS row"]
    for rel, target, fk in links:
        clauses.append(f"MATCH (p{fk}:{target} {{{fk}: row.parents.{fk}}})")
    clauses.extend([f"MERGE (n:{label} {{{key}: row.id}})", "SET n = row.props"])
    for rel, _, fk in links:
        clauses.append(f"MERGE (n)-[:{rel}]->(p{fk})")
    clauses.append("RETURN count(*) AS written")
    query = "\n".join(clauses)
    with (DATA_DIR / f"{filename}.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = records(csv.DictReader(source), fields, key, links)
        total = 0
        while batch := list(islice(rows, 1000)):
            session.execute_write(write_batch, query, batch)
            total += len(batch)
    print(f"{label}: {total} rows processed")


def main():
    settings = config()
    for filename, *_ in TABLES:
        path = DATA_DIR / f"{filename}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")
    with GraphDatabase.driver(settings["URI"], auth=(settings["USERNAME"], settings["PASSWORD"])) as driver:
        with driver.session(database=settings.get("DATABASE") or None) as session:
            for _, label, key, _, _ in TABLES:
                session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) "
                            f"REQUIRE n.{key} IS UNIQUE").consume()
            for table in TABLES:
                load_table(session, *table)


if __name__ == "__main__":
    main()
