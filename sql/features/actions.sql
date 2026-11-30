-- One row per on-ball action, in match order, with the two labels the action
-- value models learn: does the team of the action score, or concede, within
-- this action and the 9 that follow?
--
-- The action types follow SPADL, the format of the VAEP paper. Passes,
-- carries, dribbles and shots are the actions we value. Interceptions,
-- clearances, fouls and bad touches are there for context, so that a ball
-- lost or won shows up in the sequence. Ball receipts, pressures and ball
-- recoveries are left out, as in SPADL.
-- Tackles and keeper actions are missing because our events table can't
-- tell them apart from the rest. StatsBomb's Duel mixes tackles with lost
-- aerial duels, and its Goal Keeper events mix saves and claims with "shot
-- faced" and "goal conceded", which only echo the shot before them.
-- Penalties are left out, like in the xG model, and own goals too: there are
-- only 128 and no action of the scoring team leads to them.
CREATE OR REPLACE TABLE actions AS
WITH kept AS (
    SELECT
        event_id AS action_id,
        match_id,
        period,
        event_index,
        minute,
        second,
        team,
        player,
        CASE type
            WHEN 'Pass' THEN 'pass'
            WHEN 'Carry' THEN 'carry'
            WHEN 'Dribble' THEN 'dribble'
            WHEN 'Shot' THEN 'shot'
            WHEN 'Interception' THEN 'interception'
            WHEN 'Clearance' THEN 'clearance'
            WHEN 'Foul Committed' THEN 'foul'
            WHEN 'Miscontrol' THEN 'bad_touch'
        END AS type,
        -- StatsBomb gives every action from the point of view of its own
        -- team, attacking towards x = 120
        x,
        y,
        COALESCE(pass_end_x, carry_end_x, shot_end_x, x) AS end_x,
        COALESCE(pass_end_y, carry_end_y, shot_end_y, y) AS end_y,
        -- A pass with no outcome reached a teammate. A carry always ends with
        -- the ball still there. The other types have no outcome in our table
        CASE type
            WHEN 'Pass' THEN pass_outcome IS NULL
            WHEN 'Carry' THEN TRUE
            WHEN 'Dribble' THEN dribble_outcome = 'Complete'
            WHEN 'Shot' THEN shot_outcome = 'Goal'
        END AS success,
        type = 'Shot' AND shot_outcome = 'Goal' AS is_goal
    FROM events
    WHERE type IN ('Pass', 'Carry', 'Dribble', 'Shot', 'Interception',
                   'Clearance', 'Foul Committed', 'Miscontrol')
      AND shot_type IS DISTINCT FROM 'Penalty'
),
numbered AS (
    SELECT
        *,
        -- 1, 2, 3... through the whole match, so "the next 9" is n + 1 to n + 9
        ROW_NUMBER() OVER (PARTITION BY match_id ORDER BY period, event_index) AS n
    FROM kept
),
labels AS (
    SELECT
        a.match_id,
        a.n,
        COALESCE(BOOL_OR(b.is_goal AND b.team = a.team), FALSE) AS scores,
        COALESCE(BOOL_OR(b.is_goal AND b.team <> a.team), FALSE) AS concedes
    FROM numbered AS a
    -- A goal after half-time doesn't count for an action before it
    LEFT JOIN numbered AS b
      ON b.match_id = a.match_id AND b.period = a.period AND b.n BETWEEN a.n AND a.n + 9
    GROUP BY a.match_id, a.n
)
SELECT
    a.action_id, a.match_id, a.period, a.n, a.minute, a.second, a.team, a.player,
    a.type, a.x, a.y, a.end_x, a.end_y, a.success, a.is_goal,
    l.scores, l.concedes
FROM numbered AS a
JOIN labels AS l USING (match_id, n)
ORDER BY a.match_id, a.n;