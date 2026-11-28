MATCH (driver:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(result:Result)
      -[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(season:Season {year: $season})
RETURN driver.forename + ' ' + driver.surname AS driver,
       season.year AS season,
       count(DISTINCT CASE WHEN result.position IN [1, 2, 3] THEN race END) AS podiums
