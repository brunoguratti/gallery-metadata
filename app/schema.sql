-- Gallery metadata worker state.
--
-- This database belongs to the worker, not to Immich. Immich remains the source
-- of truth for assets, descriptions and tags; these tables only remember what the
-- worker has done and what it still owes the library.

CREATE TABLE IF NOT EXISTS assets (
    asset_id             text PRIMARY KEY,
    asset_type           text NOT NULL DEFAULT '',
    original_file_name   text NOT NULL DEFAULT '',
    live_photo_video_id  text,
    source_updated_at    timestamptz,
    status               text NOT NULL DEFAULT 'pending'
                         CONSTRAINT assets_status_check
                         CHECK (status IN (
                             'pending', 'processing', 'done', 'skipped', 'failed', 'dead', 'trashed'
                         )),
    attempts             int NOT NULL DEFAULT 0,
    next_attempt_at      timestamptz NOT NULL DEFAULT now(),
    last_error           text,
    visual_caption       text,
    generated_description text,
    description_written  text,
    transcript           text,
    transcript_language  text,
    duration_s           double precision,
    tags                 jsonb NOT NULL DEFAULT '[]'::jsonb,
    tags_pending         jsonb,
    place_tags           jsonb NOT NULL DEFAULT '[]'::jsonb,
    place_tags_pending   jsonb,
    metadata             jsonb NOT NULL DEFAULT '{}'::jsonb,
    processed_at         timestamptz,
    created_at           timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now()
);

-- Added after the first release, so keep it idempotent for existing databases.
ALTER TABLE assets ADD COLUMN IF NOT EXISTS place_tags jsonb NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE assets ADD COLUMN IF NOT EXISTS tags_pending jsonb;
ALTER TABLE assets ADD COLUMN IF NOT EXISTS place_tags_pending jsonb;
-- The motion clip a Live Photo links to (only set on the still image). The clip
-- itself is an Immich internal and must never be described on its own.
ALTER TABLE assets ADD COLUMN IF NOT EXISTS live_photo_video_id text;

-- 'trashed' was added after the first release. Rebuild the inline check so an
-- existing database accepts it as well (the drop is a no-op on a fresh one).
ALTER TABLE assets DROP CONSTRAINT IF EXISTS assets_status_check;
ALTER TABLE assets ADD CONSTRAINT assets_status_check
    CHECK (status IN ('pending', 'processing', 'done', 'skipped', 'failed', 'dead', 'trashed'));

CREATE INDEX IF NOT EXISTS assets_live_photo_video_idx
    ON assets (live_photo_video_id)
    WHERE live_photo_video_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS assets_work_idx
    ON assets (status, next_attempt_at, created_at);
CREATE INDEX IF NOT EXISTS assets_processed_idx
    ON assets (processed_at DESC NULLS LAST);

-- tag_cache was removed: the resolver reloads Immich's tag list directly.
DROP TABLE IF EXISTS tag_cache;

-- Reverse-geocode cache: a rounded coordinate -> the (parent, child) place tag
-- pairs and the raw Nominatim answer. Shared across restarts so a public
-- Nominatim instance is queried once per distinct spot, not once per asset.
CREATE TABLE IF NOT EXISTS geocode_cache (
    coord      text PRIMARY KEY,
    pairs      jsonb NOT NULL DEFAULT '[]'::jsonb,
    payload    jsonb,
    fetched_at timestamptz NOT NULL DEFAULT now()
);

-- One row per discovery or drain run, for the status endpoint and troubleshooting.
CREATE TABLE IF NOT EXISTS runs (
    id          bigserial PRIMARY KEY,
    kind        text NOT NULL,
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    discovered  int NOT NULL DEFAULT 0,
    processed   int NOT NULL DEFAULT 0,
    failed      int NOT NULL DEFAULT 0,
    detail      jsonb NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS runs_started_idx ON runs (started_at DESC);

-- Flat tag vocabulary, kept stable with embeddings. A new model suggestion that
-- is close enough to an existing tag becomes that tag instead of a variant.
CREATE TABLE IF NOT EXISTS tag_vocabulary (
    name       text PRIMARY KEY,
    vector     jsonb,
    model      text,
    uses       int NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- Human/previous spellings mapped onto a canonical tag name.
CREATE TABLE IF NOT EXISTS tag_aliases (
    alias      text PRIMARY KEY,
    canonical  text NOT NULL,
    origin     text NOT NULL DEFAULT 'ai',
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Runtime overrides for a small set of settings, editable from the console.
CREATE TABLE IF NOT EXISTS settings (
    key        text PRIMARY KEY,
    value      text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
