MATCH (result:Result)-[:BY_DRIVER]->(:Driver {driverId: $driver_id})
MATCH (result)-[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(circuit:Circuit {circuitId: $circuit_id})
WHERE date(race.date) < date($race_date)
RETURN circuit.circuit_name AS circuit,
       count(DISTINCT race.raceId) AS appearances,
       count(DISTINCT CASE WHEN result.position >= 1 AND result.position <= 3 THEN race.raceId END) AS podiums,
       toString(max(date(race.date))) AS latest_race_date
