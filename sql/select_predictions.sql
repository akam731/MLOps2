SELECT p.request_id, p.position, p.inputs, p.predicted_class, p.score
FROM predictions p JOIN api_requests r ON r.id = p.request_id
WHERE r.created_at >= %s AND r.endpoint IN ('/ask', '/ask/batch')
ORDER BY r.created_at, p.position;
