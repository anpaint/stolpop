COMMENT = ("#", "!")


def _is_data(line):
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith(COMMENT)
