"""Собирает data/documents.csv из трёх татарских сказок в data/raw."""

import csv
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TALES = [
    ("shurale.txt", "Шүрәле", "SH"),
    ("su_anasy.txt", "Су анасы", "SA"),
    ("kaja_saryk.txt", "Кәҗә белән Сарык хикәясе", "KS"),
]
HEADINGS = {"I", "II", "III", "IV", "V", "(Бер авыл малае авызыннан)"}

# В исходном TXT «Су анасы» две стихотворные строки перенесены на новую строку.
CONTINUATIONS = {"бертуктамый этләр өрә;", "инде мин кайда барыйм?»"}


def couplets(path):
    """Возвращает номера строк исходного TXT и текст каждого двустишия."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    stanza = []
    # Пустая строка в конце завершает последнюю строфу.
    for number, raw_line in enumerate(lines + [""], start=1):
        line = raw_line.strip()
        if not line or line in HEADINGS:
            if len(stanza) % 2:
                raise ValueError(f"{path.name}, строка {stanza[-1][0]} осталась без пары")
            for index in range(0, len(stanza), 2):
                start, _, first = stanza[index]
                _, end, second = stanza[index + 1]
                text = f"{first}\n{second}"
                # В «Шүрәле» окончание слова перенесено в начало второго стиха.
                text = text.replace("күбәләк-\nләр ", "күбәләкләр\n")
                yield start, end, text
            stanza = []
        elif path.name == "su_anasy.txt" and line in CONTINUATIONS:
            if not stanza:
                raise ValueError(f"{path.name}, строка {number} без начала переноса")
            start, _, previous = stanza[-1]
            stanza[-1] = (start, number, f"{previous} {line}")
        else:
            stanza.append((number, number, line))


def main():
    rows = []
    for filename, title, prefix in TALES:
        fragments = list(couplets(DATA_DIR / "raw" / filename))
        if not fragments:
            raise ValueError(f"В файле {filename} нет двустиший")
        for index, (start, end, text) in enumerate(fragments, start=1):
            doc_id = f"{prefix}_{index:03d}"
            rows.append((doc_id, title, filename, start, end, text))
        print(f"{filename} -> {len(fragments)}")

    output = DATA_DIR / "documents.csv"
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["doc_id", "title", "source", "line_start", "line_end", "text"])
        writer.writerows(rows)
    print(f"{output.name} -> {len(rows)}")


if __name__ == "__main__":
    main()
