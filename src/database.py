from sqlalchemy import create_engine, text

from config import DATABASE_URL

if not DATABASE_URL:
    raise ValueError("DATABASE_URL is missing from .env")

engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def test_connection():
    with engine.connect() as connection:
        version = connection.execute(text("SELECT version()")).scalar()

    print(f"Connected to PostgreSQL: {version}")
