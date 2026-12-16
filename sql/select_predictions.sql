SELECT o.log_id, o.position, i.datas, o.predicted_class, o.score
FROM public."output" o
JOIN public."input" i ON i.id = o.input_id
JOIN public."log" l ON l.id = o.log_id
WHERE l.created_at >= %s AND l.endpoint IN ('/ask', '/ask/batch')
ORDER BY l.created_at, o.position;
