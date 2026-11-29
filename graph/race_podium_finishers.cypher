MATCH (race:Race {raceId: $race_id})<-[:FOR_RACE]-(result:Result)-[:BY_DRIVER]->(driver:Driver)
WHERE result.position IN [1, 2, 3]
WITH DISTINCT race, result.position AS position, driver.driverId AS driver_id,
     driver.forename + ' ' + driver.surname AS driver
ORDER BY position, driver, driver_id
RETURN race.name AS race, race.year AS season,
       collect({position: position, driver: driver, driver_id: driver_id}) AS podium
