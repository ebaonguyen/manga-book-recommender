from sqlalchemy import create_engine, text
from config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True
)


def test_connection():
    with engine.connect() as connection:
        result = connection.execute(text("SELECT version()"))
        print("Connected to PostgreSQL:")
        print(result.scalar())