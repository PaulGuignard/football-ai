-- One row per on-ball action, in match order, with the two labels the action
-- value models learn: does the team of the action score, or concede, within
-- this action and the 9 that follow?
--
-- The action types and their outcomes follow SPADL, the format of the VAEP
-- paper, as converted from StatsBomb by the socceraction library. Passes,
-- carries, dribbles and shots are the actions we value. Tackles,
-- interceptions, clearances, keeper actions, fouls and bad touches are there
-- so that a ball won or lost shows up where it happens. Without them, the
-- first pass after a save would take the credit for the save.
-- Left out, as in SPADL: ball receipts, pressures, ball recoveries, lost
-- aerial duels, and the keeper's "shot faced" and "goal conceded", which
-- only echo the shot before them.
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
        CASE
            WHEN type = 'Pass' THEN 'pass'
            WHEN type = 'Carry' THEN 'carry'
            WHEN type = 'Dribble' THEN 'dribble'
            WHEN type = 'Shot' THEN 'shot'
            WHEN type = 'Duel' THEN 'tackle'
            WHEN type = 'Interception' THEN 'interception'
            WHEN type = 'Clearance' THEN 'clearance'
            WHEN goalkeeper_type = 'Shot Saved' THEN 'keeper_save'
            WHEN goalkeeper_type IN ('Collected', 'Keeper Sweeper') THEN 'keeper_claim'
            WHEN goalkeeper_type = 'Punch' THEN 'keeper_punch'
            WHEN type = 'Foul Committed' THEN 'foul'
            WHEN type = 'Miscontrol' THEN 'bad_touch'
        END AS type,
        -- StatsBomb gives every action from the point of view of its own
        -- team, attacking towards x = 120
        x,
        y,
        COALESCE(pass_end_x, carry_end_x, shot_end_x, x) AS end_x,
        COALESCE(pass_end_y, carry_end_y, shot_end_y, y) AS end_y,
        CASE type
            -- A pass with no outcome reached a teammate
            WHEN 'Pass' THEN pass_outcome IS NULL
            WHEN 'Carry' THEN TRUE
            WHEN 'Dribble' THEN dribble_outcome = 'Complete'
            WHEN 'Shot' THEN shot_outcome = 'Goal'
            WHEN 'Duel' THEN duel_outcome IS DISTINCT FROM 'Lost In Play'
                         AND duel_outcome IS DISTINCT FROM 'Lost Out'
            WHEN 'Interception' THEN interception_outcome IS DISTINCT FROM 'Lost In Play'
                                 AND interception_outcome IS DISTINCT FROM 'Lost Out'
            WHEN 'Goal Keeper' THEN goalkeeper_outcome IS DISTINCT FROM 'In Play Danger'
                                AND goalkeeper_outcome IS DISTINCT FROM 'No Touch'
        END AS success,
        type = 'Shot' AND shot_outcome = 'Goal' AS is_goal
    FROM events
    WHERE (type IN ('Pass', 'Carry', 'Dribble', 'Shot', 'Interception', 'Clearance',
                    'Foul Committed', 'Miscontrol')
           OR (type = 'Duel' AND duel_type = 'Tackle')
           OR goalkeeper_type IN ('Shot Saved', 'Collected', 'Keeper Sweeper', 'Punch'))
      AND shot_type IS DISTINCT FROM 'Penalty'
      -- A handful of keeper events have no location
      AND x IS NOT NULL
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