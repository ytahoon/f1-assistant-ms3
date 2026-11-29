MATCH (constructor:Constructor {constructorId: $constructor_id})<-[:FOR_CONSTRUCTOR]-(result:Result)
      -[:FOR_RACE]->(:Race)-[:IN_SEASON]->(season:Season {year: $season})
RETURN constructor.constructor_name AS constructor, season.year AS season,
       sum(result.points) AS grand_prix_points
