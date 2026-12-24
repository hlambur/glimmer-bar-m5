"""Additional short coding prompts kept separate from tuning and correctness checks."""

PROMPTS = {
    "typescript": "Write a TypeScript module for retrying requests with exponential backoff, full jitter and cancellation via AbortSignal. Include a typed options object, validation and a short usage example.",
    "sql": "Write a PostgreSQL migration for a multi-tenant project tracker with organizations, members, projects and tickets. Include foreign keys, useful indexes, a check constraint, and a rollback migration.",
    "go": "Write a Go fan-out worker pool for processing image filenames. Use a context, channels, a bounded number of workers, clear ownership of channel closing, error handling and example usage.",
    "python_tests": "Write a pytest module for a pagination function. Provide fixtures and realistic mock responses and cover an empty page, a duplicate cursor, malformed JSON, two pages and rate limiting.",
    "rust": "Write a Rust module for a generic circular queue with a fixed capacity, push, pop, peek, len, is_full and is_empty. Avoid unsafe code. Include unit tests covering wrap-around and the full case.",
    "swift": "Write a Swift actor that coalesces duplicate async downloads by URL, keeps an in-flight task dictionary and supports cancelling all requests. Include a short example and tests.",
    "shell": "Write a Bash script that scans a directory of CSV files and prints a report of file size, modification time and row counts. Include argument parsing, robust error handling and a usage message. Keep paths with spaces intact.",
    "python_api": "Write a Python HTTP API client using only the standard library, type hints and dataclasses. Support cursor pagination and rate limiting, and include a small self-contained example.",
}


def run(port, engine, emit):
    from workload import measure, user

    for case, prompt in PROMPTS.items():
        msg = prompt + " Give complete source code only. Include imports."
        r = measure(port, engine, [user(msg)], 192)
        r.update(case="write_" + case, seed=0, token_budget=192)
        emit(r)
