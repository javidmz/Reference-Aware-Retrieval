import json


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def strip_section_prefix(content, section):
    prefix = f"{section}."
    if content.startswith(prefix):
        return content[len(prefix):].lstrip()
    return content


def prepare_data(rows):
    section_to_row = {(row["metadata"]["title"], row["metadata"]["section"]): row for row in rows}

    result = []
    for row in rows:
        title = row["metadata"]["title"]
        section = row["metadata"]["section"]

        if "." not in section:
            # pure "Maddə X" header row, no standalone content of its own — drop it
            continue

        if section.count(".") >= 2:
            parent_section = row["metadata"]["parentSection"]
            parent_row = section_to_row.get((title, parent_section))

            if parent_row is None:
                raise ValueError(f"Parent section {parent_section} not found for section {section} in '{title}'")

            if "." in parent_row["metadata"]["section"]:
                # normal nested subitem (e.g. 18.2.1 -> 18.2): fold into parent, drop self
                child_content = strip_section_prefix(row["content"], section)
                parent_row["content"] = parent_row["content"] + " " + child_content
                continue
            # else: "Qeyd"-style item whose parent is an article header (e.g. 72.Q.1 -> 72)
            # keep it as its own standalone row

        result.append(row)

    return result


if __name__ == "__main__":
    rows = load_rows("data/section-data.ndjson")

    prepared_rows = prepare_data(rows)

    with open("data/prepared_data.jsonl", "w", encoding="utf-8") as f:
        for row in prepared_rows:
            record = {
                "content": row["content"],
                "metadata": {
                    "title": row["metadata"]["title"],
                    "section": row["metadata"]["section"],
                },
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
