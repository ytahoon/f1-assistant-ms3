MATCH (driver:Driver {driverId: $driver_id}), (race:Race {raceId: $race_id})
CALL (driver, race) {
    OPTIONAL MATCH (result:Result)-[:BY_DRIVER]->(driver)
    WHERE (result)-[:FOR_RACE]->(race)
    OPTIONAL MATCH (result)-[:FOR_CONSTRUCTOR]->(constructor:Constructor)
    // Do not choose a grid or constructor by looking at the target race's outcome.
    RETURN CASE WHEN count(result) = 1 THEN max(result.grid) END AS grid,
           CASE WHEN count(result) = 1 THEN max(constructor.constructorId) END AS constructor_id,
           count(result) AS result_count
}
CALL (driver, race) {
    OPTIONAL MATCH (qualifying:Qualifying)-[:BY_DRIVER]->(driver)
    WHERE (qualifying)-[:FOR_RACE]->(race)
    OPTIONAL MATCH (qualifying)-[:FOR_CONSTRUCTOR]->(constructor:Constructor)
    RETURN CASE WHEN count(qualifying) = 1 THEN max(qualifying.position) END AS qualifying_position,
           CASE WHEN count(qualifying) = 1 THEN max(constructor.constructorId) END AS qualifying_constructor_id
}
WITH grid, result_count, qualifying_position, coalesce(constructor_id, qualifying_constructor_id) AS team
WHERE result_count > 0 OR qualifying_position IS NOT NULL
RETURN grid, qualifying_position, team AS constructor_id
LIMIT 1
