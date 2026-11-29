MATCH (driver:Driver)<-[:BY_DRIVER]-(:Result)
      -[:FOR_RACE]->(:Race)-[:IN_SEASON]->(season:Season {year: $season})
WITH DISTINCT season, driver.driverId AS driver_id, driver.forename + ' ' + driver.surname AS driver
ORDER BY driver, driver_id
RETURN season.year AS season, count(*) AS driver_count,
       collect({driver: driver, driver_id: driver_id}) AS drivers
