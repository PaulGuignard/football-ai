-- The actions to value: passes, carries, dribbles and shots, in match order.
-- Penalties are left out, as for the xG: they say nothing about open play.
-- n numbers the actions of a match one after the other, so an action and the
-- 9 that follow it are simply n to n + 9. Built once as a temporary table
-- because every query below needs it.
CREATE TEMP TABLE actions AS
SELECT
    match_id,
    period,
    team,
    possession,
    type,
    x,
    type = 'Shot' AND shot_outcome = 'Goal' AS is_goal,
    ROW_NUMBER() OVER (PARTITION BY match_id ORDER BY period, event_index) AS n
FROM events
WHERE type IN ('Pass', 'Carry', 'Dribble', 'Shot')
  AND shot_type IS DISTINCT FROM 'Penalty';

-- The labels: does the team of the action score, or concede, within its next
-- 10 actions? The window starts at the action itself, so a shot that goes in
-- counts as scoring. Goals in the other half of the match don't count.
CREATE TEMP TABLE labelled AS
SELECT
    a.match_id,
    a.n,
    a.type,
    a.x,
    COALESCE(BOOL_OR(b.is_goal AND b.team = a.team), FALSE) AS scores,
    COALESCE(BOOL_OR(b.is_goal AND b.team <> a.team), FALSE) AS concedes
FROM actions AS a
LEFT JOIN actions AS b
  ON b.match_id = a.match_id AND b.period = a.period AND b.n BETWEEN a.n AND a.n + 9
GROUP BY a.match_id, a.n, a.type, a.x;

-- 1. How many actions of each type, and how often a goal follows
SELECT
    COALESCE(type, 'All') AS type,
    COUNT(*) AS actions,
    ROUND(100.0 * AVG(scores::INT), 2) AS scores_pct,
    ROUND(100.0 * AVG(concedes::INT), 2) AS concedes_pct
FROM labelled
GROUP BY ROLLUP (type)
ORDER BY actions DESC;

-- 2. When a pass, carry or dribble is followed by a goal within 10 actions,
-- is it the same attack? StatsBomb numbers each possession in a match
WITH followed_by_goal AS (
    SELECT
        a.match_id,
        a.n,
        BOOL_OR(b.possession = a.possession) AS same_possession
    FROM actions AS a
    JOIN actions AS b
      ON b.match_id = a.match_id AND b.period = a.period AND b.team = a.team
     AND b.is_goal AND b.n BETWEEN a.n AND a.n + 9
    WHERE a.type <> 'Shot'
    GROUP BY a.match_id, a.n
)
SELECT
    COUNT(*) AS actions,
    ROUND(100.0 * AVG(same_possession::INT), 1) AS same_possession_pct
FROM followed_by_goal;

-- 3. Where the action starts, in 10-yard bands towards the opponent's goal.
-- The closer to goal, the more often the team scores soon after
SELECT
    CAST(LEAST(FLOOR(x / 10) * 10, 110) AS INTEGER) AS from_x,
    COUNT(*) AS actions,
    ROUND(100.0 * AVG(scores::INT), 2) AS scores_pct,
    ROUND(100.0 * AVG(concedes::INT), 2) AS concedes_pct
FROM labelled
WHERE type <> 'Shot'
GROUP BY ALL
ORDER BY 1;