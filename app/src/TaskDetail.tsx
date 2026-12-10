import { DateTime } from "luxon";
import { copyToClibpoard } from "./clipboard";
import { createUseStyles } from "react-jss";
import React from "react";
import { Job } from "./reducers";
import { ProgressBar } from "react-bootstrap";
import { useMessages } from "./ui/messages";
import { useAppSelector, useNavigate } from "./store";
import { linkProps } from "./routes";
import { StatusBadge } from "./StatusBadge";
import Modal from "react-bootstrap/Modal";

function formatms(t: undefined | string) {
  if (t) {
    const date = DateTime.fromISO(t);
    return date.toLocaleString(DateTime.DATETIME_FULL_WITH_SECONDS);
  }
  return "N/A";
}

function formatDuration(start?: string, end?: string): string {
  if (!start) return "N/A";
  const startDt = DateTime.fromISO(start);
  const endDt = end ? DateTime.fromISO(end) : DateTime.now();
  const secs = endDt.diff(startDt, "seconds").seconds;
  if (isNaN(secs) || secs < 0) return "N/A";
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const s = Math.floor(secs % 60);
  return h > 0 ? `${h}h ${m}m ${s}s` : m > 0 ? `${m}m ${s}s` : `${s}s`;
}

/** Whether the job had started before the displayed run submitted it: the
 * submit time is the one of the run, the start time the one of the job, which
 * is shared by all the runs (and experiments) submitting it */
function reusedJob(job: Job): boolean {
  if (!job.submitted || !job.start) return false;
  const submitted = DateTime.fromISO(job.submitted);
  const start = DateTime.fromISO(job.start);
  return submitted.isValid && start.isValid && start < submitted;
}

/** Process identification, e.g. "running, SLURM job 1234" or "pid 42
 * (local)"; running or not is left out when it is not known */
function processLabel(proc: NonNullable<Job["process"]>): string {
  const parts: string[] = [];
  if (proc.running != null) parts.push(proc.running ? "running" : "not running");
  if (proc.pid != null) {
    parts.push(
      proc.type === "slurm"
        ? `SLURM job ${proc.pid}`
        : `pid ${proc.pid}${proc.type ? ` (${proc.type})` : ""}`,
    );
  } else if (proc.type) {
    parts.push(proc.type);
  }
  return parts.join(", ");
}

const useStyles = createUseStyles({
  level: {
    fontWeight: "bold",
  },
  progress_details: {
    maxWidth: "300px",
  },
  details: {
    display: "grid",
    gridTemplateColumns: "1fr 3fr",
    padding: "5px",
    margin: "5px",
    rowGap: "4px",
  },
  what: {
    fontWeight: "bold",
  },
});

export const TaskDetailBody = ({ job }: { job: Job }) => {
  const classes = useStyles();
  const { success, error } = useMessages();
  const allJobs = useAppSelector((state) => state.db.jobs);
  const route = useAppSelector((state) => state.db.route);
  const navigate = useNavigate();

  const carbon = job.carbon;
  const proc = job.process;

  // Dependencies, with their job when known (to show its state and link to it)
  const dependencies = (job.dependsOn || []).map((depId) => ({
    jobId: depId,
    job: allJobs.byId[depId] as Job | undefined,
  }));

  return (
    <div className={classes.details}>
          <span className={classes.what}>Status</span>
          <div
            className="job-detail-status"
            data-status={job.status}
            data-failure={job.failureReason || undefined}
          >
            {job.failureIcon ? `${job.failureIcon} ` : ""}
            {job.status}
            {job.failureReason
              ? ` (${job.failureReason}: ${job.failureDescription || ""})`
              : ""}
            {job.schedulerState && job.schedulerState !== job.status
              ? ` — scheduler: ${job.schedulerState}`
              : ""}
          </div>

          {job.pending && (
            <>
              <span className={classes.what}>Pending</span>
              <div
                className="job-detail-pending"
                data-reason={job.pending.reason}
                data-stuck={job.pending.stuck ? "true" : undefined}
              >
                {job.pending.stuck ? "⚠ " : ""}
                {job.pending.description}
              </div>
            </>
          )}

          {job.failure && (job.failure.message || job.failure.code !== null) && (
            <>
              <span className={classes.what}>Failure</span>
              <div className="job-detail-failure">
                {job.failure.message && (
                  <div className="failure-message">{job.failure.message}</div>
                )}
                {job.failure.job_message && (
                  <div className="failure-job-message small">
                    the job reported: {job.failure.job_message}
                  </div>
                )}
                <div className="text-muted small">
                  {job.failure.location && (
                    <span className="failure-location">
                      raised at <code>{job.failure.location}</code>
                    </span>
                  )}
                  {job.failure.location && job.failure.code !== null ? " — " : ""}
                  {job.failure.code !== null && `exit code ${job.failure.code}`}
                  {job.failure.message ? "" : " (no message recorded)"}
                  {" — see the Logs tab for the full output"}
                </div>
              </div>
            </>
          )}

          <span className={classes.what}>Path</span>
          <div>
            <span
              className="clipboard"
              onClick={() =>
                copyToClibpoard(job.locator)
                  .then(() => success(`Job folder copied: ${job.locator}`))
                  .catch(() => error("Error when copying job path"))
              }
            >
              {job.locator}
            </span>
          </div>

          <span className={classes.what}>Submitted</span>
          <div>
            {formatms(job.submitted)}
            {reusedJob(job) && (
              <span className="text-muted">
                {" "}
                (already started by another run or experiment: this run
                reused the job)
              </span>
            )}
          </div>

          <span className={classes.what}>Start</span>
          <div>{formatms(job.start)}</div>

          <span className={classes.what}>End</span>
          <div>{formatms(job.end)}</div>

          <span className={classes.what}>Duration</span>
          <div>{formatDuration(job.start, job.end)}</div>

          {job.exitCode !== null && job.exitCode !== undefined && (
            <>
              <span className={classes.what}>Exit code</span>
              <div>{job.exitCode}</div>
            </>
          )}

          {job.retries && (
            <>
              <span className={classes.what}>Retries</span>
              <div>
                {job.retries}
                {" (only timeouts are retried)"}
              </div>
            </>
          )}

          {job.execution && job.execution.summary && (
            <>
              <span className={classes.what}>Runs on</span>
              <div className="job-detail-execution">{job.execution.summary}</div>
            </>
          )}

          {proc && (
            <>
              <span className={classes.what}>Process</span>
              <div>
                {processLabel(proc)}
                {proc.cpuPercent != null ? `, CPU ${proc.cpuPercent.toFixed(1)}%` : ""}
                {proc.memoryMb != null ? `, ${proc.memoryMb.toFixed(0)} MB` : ""}
                {proc.numThreads != null ? `, ${proc.numThreads} threads` : ""}
                {proc.detail ? ` — ${proc.detail}` : ""}
              </div>
            </>
          )}

          {carbon && (
            <>
              <span className={classes.what}>Carbon</span>
              <div>
                <b>{(carbon.co2kg ?? 0).toFixed(4)} kg CO₂</b>
                {carbon.energyKwh != null
                  ? `, ${carbon.energyKwh.toFixed(4)} kWh`
                  : ""}
                {(carbon.cpuPowerW ?? 0) +
                  (carbon.gpuPowerW ?? 0) +
                  (carbon.ramPowerW ?? 0) >
                0
                  ? ` — CPU ${carbon.cpuPowerW?.toFixed(0)}W / GPU ${carbon.gpuPowerW?.toFixed(
                      0,
                    )}W / RAM ${carbon.ramPowerW?.toFixed(0)}W`
                  : ""}
                {carbon.region ? ` [${carbon.region}]` : ""}
                {carbon.isFinal ? " (final)" : " (live)"}
              </div>
            </>
          )}

          <span className={classes.what}>Tags</span>
          <div className="job-detail-tags">
            {job.tags.map((tag) => (
              <span key={tag[0]} className="tag">
                <span className="name">{tag[0]}</span>
                <span className="value">{tag[1]}</span>
              </span>
            ))}
          </div>

          <span className={classes.what}>Dependencies</span>
          <div className="dependencies">
            {dependencies.length === 0 && (
              <span className="text-muted">(no dependencies)</span>
            )}
            {dependencies.map(({ jobId, job: dep }) => {
              const status = dep?.status || "unknown";
              const content = (
                <>
                  <StatusBadge status={status} compact failure={dep} />
                  <span className="dependency-task">
                    {dep ? dep.taskId.split(".").pop() : "?"}
                  </span>
                  <code>{jobId.substring(0, 12)}</code>
                  {dep && <span className="text-muted small">{dep.taskId}</span>}
                </>
              );
              const attributes = {
                className: "dependency",
                "data-job-id": jobId,
                "data-status": status,
                "data-failure": dep?.failureReason || undefined,
              };
              // Opens the detail of the dependency (in place of this one)
              return dep ? (
                <a
                  key={jobId}
                  {...attributes}
                  title={`Show the details of ${dep.taskId}/${jobId}`}
                  {...linkProps(
                    {
                      ...route,
                      job: { taskId: dep.taskId, jobId, tab: "details" },
                    },
                    navigate,
                  )}
                >
                  {content}
                </a>
              ) : (
                <span key={jobId} {...attributes}>
                  {content}
                </span>
              );
            })}
          </div>

          {job.progress && job.progress.length > 0 && (
            <>
              <span className={classes.what}>Progress</span>
              <div className={classes.progress_details}>
                {job.progress.map((level, ix) => (
                  <div key={ix}>
                    <div className="level-desc">{level.desc || ""}</div>
                    <div>
                      <ProgressBar
                        striped
                        variant="success"
                        now={level.progress * 100}
                        label={`${Math.trunc(level.progress * 1000) / 10}%`}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
    </div>
  );
};

export default ({ job, onHide }: { job: Job; onHide: () => void }) => {
  return (
    <Modal show={true} size="xl" onHide={onHide}>
      <Modal.Header closeButton>
        <Modal.Title>Job details</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <TaskDetailBody job={job} />
      </Modal.Body>
    </Modal>
  );
};
