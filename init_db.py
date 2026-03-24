import sqlite3

DDL = """
PRAGMA foreign_keys = ON;

-- devices
CREATE TABLE IF NOT EXISTS devices (
  device_id        TEXT PRIMARY KEY,
  device_type      TEXT NOT NULL,
  model            TEXT,
  firmware_version TEXT,
  status           TEXT CHECK(status IN ('online','offline','degraded')) NOT NULL DEFAULT 'offline',
  last_seen_at     TEXT,
  created_at       TEXT NOT NULL
);

-- device_capabilities
CREATE TABLE IF NOT EXISTS device_capabilities (
  id         TEXT PRIMARY KEY,
  device_id  TEXT NOT NULL,
  capability TEXT NOT NULL,
  created_at TEXT NOT NULL,
  FOREIGN KEY(device_id) REFERENCES devices(device_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_device_capabilities_device_id
ON device_capabilities(device_id);

CREATE INDEX IF NOT EXISTS idx_device_capabilities_capability
ON device_capabilities(capability);

-- task_device_policy
CREATE TABLE IF NOT EXISTS task_device_policy (
  policy_id   TEXT PRIMARY KEY,
  policy_name TEXT NOT NULL,
  policy_json TEXT NOT NULL,
  version     INTEGER NOT NULL,
  updated_at  TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_task_device_policy_name_version
ON task_device_policy(policy_name, version);

-- workflow_runs
CREATE TABLE IF NOT EXISTS workflow_runs (
  run_id        TEXT PRIMARY KEY,
  event_type    TEXT NOT NULL,
  target_device TEXT,
  status        TEXT CHECK(status IN ('success','failed')) NOT NULL,
  started_at    TEXT NOT NULL,
  ended_at      TEXT,
  duration_ms   INTEGER,
  metrics_json  TEXT,
  FOREIGN KEY(target_device) REFERENCES devices(device_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_workflow_runs_event_type
ON workflow_runs(event_type);

CREATE INDEX IF NOT EXISTS idx_workflow_runs_target_device
ON workflow_runs(target_device);

-- workflow_steps
CREATE TABLE IF NOT EXISTS workflow_steps (
  id            TEXT PRIMARY KEY,
  run_id        TEXT NOT NULL,
  step_name     TEXT NOT NULL,
  status        TEXT CHECK(status IN ('success','failed')) NOT NULL,
  error_message TEXT,
  started_at    TEXT NOT NULL,
  ended_at      TEXT,
  FOREIGN KEY(run_id) REFERENCES workflow_runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_workflow_steps_run_id
ON workflow_steps(run_id);

CREATE INDEX IF NOT EXISTS idx_workflow_steps_step_name
ON workflow_steps(step_name);

-- device_learning
CREATE TABLE IF NOT EXISTS device_learning (
  id            TEXT PRIMARY KEY,
  scope_type    TEXT CHECK(scope_type IN ('device','event','task')) NOT NULL,
  scope_id      TEXT NOT NULL,
  learning_json TEXT NOT NULL,
  updated_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_device_learning_scope
ON device_learning(scope_type, scope_id);
"""

def init_db(db_path="memory.db"):
    con = sqlite3.connect(db_path)
    try:
        con.executescript(DDL)
        con.commit()
    finally:
        con.close()

if __name__ == "__main__":
    init_db()
    print("SQLite schema created successfully in memory.db")
