
import ast
import json
import hashlib
import sqlite3


from tqdm import tqdm
from pathlib import Path
from datasets import load_dataset
from itertools import islice


def parse_list(value):
    if not value:
        return []

    try:
        result = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            result = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError):
            return []

    if not isinstance(result, list):
        return []

    return [
        item.strip()
        for item in result
        if isinstance(item, str) and item.strip()
    ]


def prepare_recipe(recipe):
    title = (recipe["title"] or "").strip()
    ingredients = parse_list(recipe["ingredients"])
    directions = parse_list(recipe["directions"])

    if not title or not ingredients or not directions:
        return None

    text = (
        f"{title}\n"
        f"Ingredients: {'; '.join(ingredients)}\n"
        f"Directions: {' '.join(directions)}"
    )

    normalized = " ".join(text.lower().split())

    recipe_id = hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()

    return {
        "_id": recipe_id,
        "title": title,
        "ingredients": ingredients,
        "directions": directions,
        "ner": parse_list(recipe["NER"]),
        "tools": parse_list(recipe["TOOL"]),
        "duration": parse_list(recipe["DURATION"]),
        "source": recipe["source"],
        "link": recipe["link"],
        "text": text
    }



def build_database():
    dataset = load_dataset(
        "nuhuibrahim/recifine",
        split="train",
        streaming=True
    )

    conn = sqlite3.connect("data/raw/recipes.sqlite")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS recipes (
            id TEXT PRIMARY KEY,
            source TEXT,
            word_count INTEGER,
            ingredient_count INTEGER,
            payload TEXT
        )
    """)

    conn.execute("DELETE FROM recipes")
    conn.commit()

    batch = []
    total = 0
    invalid = 0

    for recipe in tqdm(dataset, desc="Processing recipes"):
        total += 1
        prepared = prepare_recipe(recipe)

        if prepared is None:
            invalid += 1
            continue

        batch.append((
            prepared["_id"],
            prepared["source"],
            len(prepared["text"].split()),
            len(prepared["ingredients"]),
            json.dumps(prepared, ensure_ascii=False)
        ))

        if len(batch) >= 5000:
            conn.executemany(
                "INSERT OR IGNORE INTO recipes VALUES (?, ?, ?, ?, ?)",
                batch
            )
            conn.commit()
            batch.clear()

    if batch:
        conn.executemany(
            "INSERT OR IGNORE INTO recipes VALUES (?, ?, ?, ?, ?)",
            batch
        )
        conn.commit()

    unique = conn.execute(
        "SELECT COUNT(*) FROM recipes"
    ).fetchone()[0]

    print("\nDataset statistics:")
    print("Total recipes:", total)
    print("Invalid recipes:", invalid)
    print("Valid recipes:", total - invalid)
    print("Unique recipes:", unique)
    print("Duplicates:", total - invalid - unique)

    conn.close()


def export_corpus():
    import pyarrow as pa
    import pyarrow.parquet as pq

    conn = sqlite3.connect("data/raw/recipes.sqlite")

    count = conn.execute(
        "SELECT COUNT(*) FROM recipes"
    ).fetchone()[0]

    if count < 500_000:
        conn.close()
        raise ValueError("Not enough unique recipes")

    cursor = conn.execute("""
        SELECT payload
        FROM recipes
        ORDER BY id
        LIMIT 500000
    """)

    schema = pa.schema([
        ("_id", pa.string()),
        ("title", pa.string()),
        ("ingredients", pa.list_(pa.string())),
        ("directions", pa.list_(pa.string())),
        ("ner", pa.list_(pa.string())),
        ("tools", pa.list_(pa.string())),
        ("duration", pa.list_(pa.string())),
        ("source", pa.string()),
        ("link", pa.string()),
        ("text", pa.string())
    ])

    with pq.ParquetWriter(
        "data/processed/corpus.parquet",
        schema,
        compression="zstd"
    ) as writer:

        with tqdm(total=500_000, desc="Exporting corpus") as progress:
            while True:
                rows = cursor.fetchmany(5000)

                if not rows:
                    break

                recipes = [
                    json.loads(row[0])
                    for row in rows
                ]

                table = pa.Table.from_pylist(
                    recipes,
                    schema=schema
                )

                writer.write_table(table)
                progress.update(len(recipes))

    conn.close()

    print("Corpus saved to data/processed/corpus.parquet")


def analyze_corpus():
    import pandas as pd

    conn = sqlite3.connect("data/raw/recipes.sqlite")

    full = pd.read_sql_query("""
        SELECT source, word_count, ingredient_count
        FROM recipes
    """, conn)

    sample = pd.read_sql_query("""
        SELECT source, word_count, ingredient_count
        FROM recipes
        ORDER BY id
        LIMIT 500000
    """, conn)

    conn.close()

    sources = pd.DataFrame({
        "Full corpus (%)":
            full["source"].value_counts(normalize=True) * 100,

        "Sample (%)":
            sample["source"].value_counts(normalize=True) * 100
    })

    print("\nSource distribution:")
    print(sources.round(3))

    statistics = pd.DataFrame({
        "Full corpus": [
            len(full),
            full["word_count"].mean(),
            full["word_count"].median(),
            full["word_count"].std(),
            full["ingredient_count"].mean(),
            full["ingredient_count"].median()
        ],
        "Sample": [
            len(sample),
            sample["word_count"].mean(),
            sample["word_count"].median(),
            sample["word_count"].std(),
            sample["ingredient_count"].mean(),
            sample["ingredient_count"].median()
        ]
    }, index=[
        "Documents",
        "Mean word count",
        "Median word count",
        "Std word count",
        "Mean ingredient count",
        "Median ingredient count"
    ])

    print("\nCorpus statistics:")
    print(statistics.round(3))

    sources.to_csv("results/source_distribution.csv")
    statistics.to_csv("results/corpus_statistics.csv")

if __name__ == "__main__":
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(parents=True, exist_ok=True)

    build_database()
    export_corpus()
    analyze_corpus()
