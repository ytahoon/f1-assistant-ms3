MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(stop:PitStop)
WHERE stop.milliseconds > 0
WITH race, min(stop.milliseconds) AS fastest_ms
MATCH (race)<-[:FOR_RACE]-(stop:PitStop)-[:BY_DRIVER]->(driver:Driver)
WHERE stop.milliseconds = fastest_ms
WITH race, fastest_ms, stop, driver, driver.forename + ' ' + driver.surname AS driver_name
ORDER BY driver_name, driver.driverId, stop.lap, stop.stop, stop.eventId
RETURN race.name AS race, race.year AS season, fastest_ms,
       collect({driver: driver_name, driver_id: driver.driverId, lap: stop.lap, stop: stop.stop}) AS stops
