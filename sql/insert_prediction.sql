INSERT INTO predictions (
    request_id, position, inputs, predicted_class, score
) VALUES (%s, %s, %s, %s, %s);
