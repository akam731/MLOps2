SELECT id, created_at, endpoint, http_status, duration_ms, inference_ms,
       error_code, prediction_count
FROM public."log"
WHERE created_at >= %s AND endpoint IN ('/ask', '/ask/batch')
ORDER BY created_at;
