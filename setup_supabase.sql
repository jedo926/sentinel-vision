-- SQL script to create the events table in Supabase
-- Run this in your Supabase SQL Editor

CREATE TABLE IF NOT EXISTS events (
    id SERIAL PRIMARY KEY,
    event_type VARCHAR(50) NOT NULL CHECK (event_type IN ('phone', 'sleeping')),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    clip_url TEXT NOT NULL,
    status VARCHAR(20) DEFAULT 'pending' CHECK (status IN ('pending', 'reviewed', 'confirmed', 'false_positive')),
    notes TEXT DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create an index on timestamp for faster queries
CREATE INDEX IF NOT EXISTS events_timestamp_idx ON events (timestamp DESC);

-- Create an index on event_type for filtering
CREATE INDEX IF NOT EXISTS events_type_idx ON events (event_type);

-- Create an index on status for filtering
CREATE INDEX IF NOT EXISTS events_status_idx ON events (status);

-- Enable Row Level Security (optional but recommended)
ALTER TABLE events ENABLE ROW LEVEL SECURITY;

-- Create a policy that allows all operations for authenticated users
-- Adjust this policy according to your security requirements
CREATE POLICY "Enable all operations for authenticated users" ON events
    FOR ALL
    TO authenticated
    USING (true)
    WITH CHECK (true);

-- Create a function to automatically update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create a trigger to automatically update updated_at
CREATE TRIGGER update_events_updated_at
    BEFORE UPDATE ON events
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();