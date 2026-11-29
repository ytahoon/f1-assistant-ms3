MATCH (driver:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(result:Result)
      -[:FOR_RACE]->(race:Race)-[:AT_CIRCUIT]->(circuit:Circuit {circuitId: $circuit_id})
WHERE ($year_from IS NULL OR race.year >= $year_from) AND race.year <= $year_to
RETURN driver.forename + ' ' + driver.surname AS driver, circuit.circuit_name AS circuit,
       $year_from AS year_from, $year_to AS year_to,
       count(DISTINCT CASE WHEN result.position = 1 THEN race END) AS wins
