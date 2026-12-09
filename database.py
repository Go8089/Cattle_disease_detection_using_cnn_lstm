
import sqlite3

from config import DATABASE_PATH


def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():

    connection = get_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            media_type TEXT NOT NULL,
            disease TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(
    filename,
    media_type,
    disease,
    confidence
):

    connection = get_connection()

    connection.execute("""
        INSERT INTO predictions (
            filename,
            media_type,
            disease,
            confidence
        )
        VALUES (?, ?, ?, ?)
    """, (
        filename,
        media_type,
        disease,
        confidence
    ))

    connection.commit()
    connection.close()


def get_predictions():

    connection = get_connection()

    records = connection.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
        LIMIT 50
    """).fetchall()

    connection.close()

    return [dict(record) for record in records]

