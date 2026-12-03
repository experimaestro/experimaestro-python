import React, { useEffect, useState } from "react";
import Form from "react-bootstrap/Form";

import { useAppSelector, useNavigate } from "./store";
import client from "./client";
import {
  formatFullDate,
  formatRunStarted,
  formatShortDate,
  formatTimestampRunId,
} from "./format";

/**
 * When the run shown (the current one, or the one of the URL) started; shown
 * even when the run selector is not (a single run)
 */
export const RunStarted: React.FC = () => {
  const currentExperiment = useAppSelector((s) => s.db.currentExperiment);
  const currentRun = useAppSelector((s) => s.db.currentRun);
  const startedAt = useAppSelector((s) => {
    if (!currentExperiment) return null;
    // The experiment is its current run (serialize_experiment)
    if (currentRun === null) return s.db.experiments.byId[currentExperiment]?.started_at;
    return s.db.runs.find((r) => (r.run_id || r.current_run_id) === currentRun)
      ?.started_at;
  });
  // The time elapsed is updated every minute
  const [, setTick] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setTick((n) => n + 1), 60_000);
    return () => window.clearInterval(timer);
  }, []);

  if (!currentExperiment) return null;
  return (
    <span
      className="run-started small text-light"
      title={startedAt ? formatFullDate(startedAt) : undefined}
    >
      {formatRunStarted(startedAt)}
    </span>
  );
};

/** Run option label: the run id is shown as a date when it is one */
function runLabel(id: string, startedAt?: string | null): string {
  const date = formatTimestampRunId(id);
  if (date !== null) return date;
  return startedAt ? `${id} — ${formatShortDate(startedAt)}` : id;
}

export const RunSelector: React.FC = () => {
  const navigate = useNavigate();
  const route = useAppSelector((s) => s.db.route);
  const currentExperiment = useAppSelector((s) => s.db.currentExperiment);
  const currentRunId = useAppSelector((s) =>
    currentExperiment ? s.db.experiments.byId[currentExperiment]?.current_run_id : null
  );
  const currentRun = useAppSelector((s) => s.db.currentRun);
  const runs = useAppSelector((s) => s.db.runs);

  // Fetch the run history whenever the selected experiment or its current run changes
  useEffect(() => {
    if (currentExperiment) {
      client.request_runs(currentExperiment);
    }
  }, [currentExperiment, currentRunId]);

  if (!currentExperiment || runs.length <= 1) {
    return null;
  }

  const handleChange = (event: React.ChangeEvent<HTMLSelectElement>) => {
    const runId = event.target.value || null;
    navigate({ ...route, run: runId, job: null });
  };

  return (
    <Form.Select
      value={currentRun || ""}
      onChange={handleChange}
      style={{ width: "auto" }}
      size="sm"
      title="Run"
    >
      <option value="">Current run</option>
      {runs.map((run) => {
        const id = run.run_id || run.current_run_id || "";
        const star = run.isCurrent ? "★ " : "";
        const status = run.status ? ` [${run.status}]` : "";
        return (
          <option key={id} value={id}>
            {star}
            {runLabel(id, run.started_at)}
            {status} ({run.finished_jobs}/{run.total_jobs})
          </option>
        );
      })}
    </Form.Select>
  );
};
