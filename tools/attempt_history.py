"""Identify an execution across the queue snapshot and append-only history."""
def attempt_key(row):
    # Pre-UUID campaigns retained start times or the reservation sequence.
    return row["id"], row.get("attempt_id") or (row.get("attempts"), row.get("start_time"))
