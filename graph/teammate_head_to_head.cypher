MATCH (first:Driver {driverId: $first_driver_id})<-[:BY_DRIVER]-(first_result:Result)-[:FOR_RACE]->(race:Race)
MATCH (first_result)-[:FOR_CONSTRUCTOR]->(constructor:Constructor {constructorId: $constructor_id})
WHERE ($year_from IS NULL OR race.year >= $year_from)
  AND ($year_to IS NULL OR race.year <= $year_to)
WITH first, constructor, race, min(first_result.positionOrder) AS first_finish
MATCH (second:Driver {driverId: $second_driver_id})<-[:BY_DRIVER]-(second_result:Result)-[:FOR_RACE]->(race)
MATCH (second_result)-[:FOR_CONSTRUCTOR]->(constructor)
WITH first, second, constructor, race, first_finish, min(second_result.positionOrder) AS second_finish
WHERE first_finish IS NOT NULL AND second_finish IS NOT NULL
RETURN first.forename + ' ' + first.surname AS first_driver,
       second.forename + ' ' + second.surname AS second_driver,
       constructor.constructor_name AS constructor, $year_from AS year_from, $year_to AS year_to,
       count(*) AS shared_races,
       sum(CASE WHEN first_finish < second_finish THEN 1 ELSE 0 END) AS first_ahead,
       sum(CASE WHEN second_finish < first_finish THEN 1 ELSE 0 END) AS second_ahead,
       sum(CASE WHEN first_finish = second_finish THEN 1 ELSE 0 END) AS tied
