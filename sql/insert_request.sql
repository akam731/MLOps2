INSERT INTO api_requests (
    id, created_at, method, endpoint, http_status,
    duration_ms, inference_ms, error_code, error_message,
    model_version, prediction_count
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
