WITH event_facts AS (
    SELECT id, user_id, event_type,
           (properties ->> 'training_date')::date AS training_date,
           -- The local day of the message; older events only have training_date.
           coalesce(
               (properties ->> 'message_date')::date,
               (properties ->> 'training_date')::date
           ) AS message_date,
           (properties ->> 'station_id')::bigint AS station_id,
           (properties ->> 'set_count')::integer AS set_count,
           properties ->> 'input_type' AS input_type
    FROM events
    WHERE event_type IN ('entry_saved', 'history_requested')
), first_save AS (
    SELECT DISTINCT ON (user_id)
           user_id, id AS event_id, training_date AS first_save_date,
           message_date AS first_save_message_date
    FROM event_facts
    WHERE event_type = 'entry_saved'
    ORDER BY user_id, id
), active_dates AS (
    SELECT user_id, count(DISTINCT training_date) AS active_training_dates
    FROM entries
    WHERE deleted_at IS NULL
    GROUP BY user_id
), later_history AS (
    SELECT h.*
    FROM event_facts AS h
    JOIN first_save AS f ON f.user_id = h.user_id
    WHERE h.event_type = 'history_requested'
      AND h.input_type IN ('text', 'voice', 'button')
      AND h.message_date > f.first_save_message_date
      AND h.id > f.event_id
)
SELECT u.id AS user_id,
       f.first_save_date,
       coalesce(a.active_training_dates, 0) AS active_training_dates,
       EXISTS (
           SELECT 1 FROM later_history AS h WHERE h.user_id = u.id
       ) AS returned_later_for_history,
       EXISTS (
           SELECT 1
           FROM later_history AS h
           JOIN event_facts AS s
             ON s.user_id = h.user_id
            AND s.event_type = 'entry_saved'
            AND s.set_count > 0
            AND s.station_id = h.station_id
            AND s.training_date = h.training_date
            AND s.id > h.id
           WHERE h.user_id = u.id
       ) AS saved_after_history_same_station
FROM users AS u
LEFT JOIN first_save AS f ON f.user_id = u.id
LEFT JOIN active_dates AS a ON a.user_id = u.id
ORDER BY u.id;
