import React, { useEffect, useState } from "react";
import Form from "react-bootstrap/Form";

import { useAppSelector, useNavigate } from "./store";
import { Run } from "./reducers";
import client from "./client";
import {
  formatFullDate,
  formatRelative,
  formatRunStarted,
  formatShortDate,
  formatTimestampRunId,
} from "./format";

/** The times elapsed are updated every minute */
function useMinuteTick() {
  const [, setTick] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setTick((n) => n + 1), 60_000);
    return () => window.clearInterval(timer);
  }, []);
}

function runIdOf(run: Run): string {
  return run.run_id || run.current_run_id || "";
}

/** Run option label: the run id is shown as a date when it is one */
function runLabel(id: string, startedAt?: string | null): string {
  const date = formatTimestampRunId(id);
  if (date !== null) return date;
  return startedAt ? `${id} — ${formatShortDate(startedAt)}` : id;
}

/**
 * The run shown, with its start: a selector, or only its start when there is
 * a single run
 */
export const RunSelector: React.FC = () => {
  const navigate = useNavigate();
  const route = useAppSelector((s) => s.db.route);
  const currentExperiment = useAppSelector((s) => s.db.currentExperiment);
  const currentRunId = useAppSelector((s) =>
    currentExperiment ? s.db.experiments.byId[currentExperiment]?.current_run_id : null
  );
  const currentRun = useAppSelector((s) => s.db.currentRun);
  const runs = useAppSelector((s) => s.db.runs);
  // The experiment is its current run (serialize_experiment)
  const currentStart = useAppSelector((s) =>
    currentExperiment ? s.db.experiments.byId[currentExperiment]?.started_at : null
  );
  const startedAt =
    currentRun === null
      ? currentStart
      : runs.find((r) => runIdOf(r) === currentRun)?.started_at;
  useMinuteTick();

  // Fetch the run history whenever the selected experiment or its current run changes
  useEffect(() => {
    if (currentExperiment) {
      client.request_runs(currentExperiment);
    }
  }, [currentExperiment, currentRunId]);

  if (!currentExperiment) return null;

  const fullDate = startedAt ? formatFullDate(startedAt) : undefined;
  if (runs.length <= 1) {
    return (
      <span className="run-started small text-muted" title={fullDate}>
        {formatRunStarted(startedAt)}
      </span>
    );
  }

  const current = runs.find((run) => run.isCurrent);
  const currentId = current && runIdOf(current);

  const handleChange = (event: React.ChangeEvent<HTMLSelectElement>) => {
    const runId = event.target.value || null;
    navigate({ ...route, run: runId, job: null });
  };

  return (
    <Form.Select
      value={currentRun === null || currentRun === currentId ? "" : currentRun}
      onChange={handleChange}
      style={{ width: "auto", maxWidth: "100%" }}
      size="sm"
      aria-label="Run"
      title={fullDate}
    >
      {currentId === undefined && <option value="">Current run</option>}
      {runs.map((run) => {
        const id = runIdOf(run);
        const status = run.status ? ` [${run.status}]` : "";
        return (
          // The current run is followed (a relaunch changes it): no identifier
          <option key={id} value={id === currentId ? "" : id} data-run-id={id}>
            {id === currentId ? "⭐ " : ""}
            {runLabel(id, run.started_at)}
            {run.started_at ? ` (${formatRelative(run.started_at)})` : ""}
            {status} ({run.finished_jobs}/{run.total_jobs})
          </option>
        );
      })}
    </Form.Select>
  );
};
