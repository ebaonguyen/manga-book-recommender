CREATE TABLE IF NOT EXISTS media_item (
    media_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    media_type VARCHAR(20) NOT NULL
        CHECK (media_type IN ('book', 'manga')),

    source VARCHAR(50) NOT NULL,
    external_id VARCHAR(100) NOT NULL,

    title TEXT NOT NULL,
    description TEXT,
    publication_year INTEGER,

    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (source, external_id)
);


CREATE TABLE IF NOT EXISTS book_details (
    media_id BIGINT PRIMARY KEY
        REFERENCES media_item(media_id) ON DELETE CASCADE,

    authors JSONB,
    languages JSONB,
    edition_count INTEGER
);


CREATE TABLE IF NOT EXISTS manga_details (
    media_id BIGINT PRIMARY KEY
        REFERENCES media_item(media_id) ON DELETE CASCADE,

    chapters INTEGER,
    volumes INTEGER,
    average_score NUMERIC,
    popularity INTEGER,
    favourites INTEGER,
    status VARCHAR(50),
    country_of_origin VARCHAR(10)
);


CREATE TABLE IF NOT EXISTS taxonomy_term (
    term_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    term_type VARCHAR(20) NOT NULL
        CHECK (term_type IN ('genre', 'subject', 'tag')),

    name TEXT NOT NULL,

    UNIQUE (term_type, name)
);


CREATE TABLE IF NOT EXISTS media_term (
    media_id BIGINT REFERENCES media_item(media_id)
        ON DELETE CASCADE,

    term_id BIGINT REFERENCES taxonomy_term(term_id)
        ON DELETE CASCADE,

    PRIMARY KEY (media_id, term_id)
);


CREATE TABLE IF NOT EXISTS raw_api_record (
    raw_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

    provider VARCHAR(50) NOT NULL,
    external_id VARCHAR(100) NOT NULL,

    response JSONB NOT NULL,
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    UNIQUE (provider, external_id)
);


-- Indexes for common lookups

CREATE INDEX IF NOT EXISTS idx_media_type
    ON media_item(media_type);

CREATE INDEX IF NOT EXISTS idx_media_title
    ON media_item(title);

CREATE INDEX IF NOT EXISTS idx_media_source
    ON media_item(source);

CREATE INDEX IF NOT EXISTS idx_taxonomy_name
    ON taxonomy_term(name);

CREATE INDEX IF NOT EXISTS idx_taxonomy_type
    ON taxonomy_term(term_type);

CREATE INDEX IF NOT EXISTS idx_media_term_term
    ON media_term(term_id);