MATCH (driver:Driver {driverId: $driver_id})<-[:BY_DRIVER]-(qualifying:Qualifying)
      -[:FOR_RACE]->(race:Race)-[:IN_SEASON]->(season:Season {year: $season})
RETURN driver.forename + ' ' + driver.surname AS driver, season.year AS season,
       count(DISTINCT CASE WHEN qualifying.q3 IS NOT NULL AND trim(qualifying.q3) <> ''
                           THEN race END) AS q3_appearances
