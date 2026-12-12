import React, { useEffect } from "react";
import { Modal, Tabs, Tab, Button } from "react-bootstrap";

import { Job } from "./reducers";
import { useAppSelector, useNavigate } from "./store";
import client from "./client";
import { TaskDetailBody } from "./TaskDetail";
import { LogPanel } from "./LogViewer";
import { FileBrowser } from "./FileBrowser";

export type JobTab = "details" | "logs" | "files";

const JobModal = ({
  job,
  tab,
  path,
  onTabChange,
  onPathChange,
  onHide,
}: {
  job: Job;
  tab: JobTab;
  path: string;
  onTabChange: (tab: JobTab) => void;
  onPathChange: (path: string) => void;
  onHide: () => void;
}) => {
  return (
    <Modal show={true} size="xl" onHide={onHide}>
      <Modal.Header closeButton>
        <Modal.Title>{job.taskId}</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <Tabs activeKey={tab} onSelect={(k) => onTabChange((k as JobTab) || "details")}>
          <Tab eventKey="details" title="Details">
            <TaskDetailBody job={job} />
          </Tab>
          <Tab
            eventKey="logs"
            title={
              job.started === false ? (
                <span title="The job has not started yet: no logs">Logs</span>
              ) : (
                "Logs"
              )
            }
            disabled={job.started === false}
          >
            {tab === "logs" && (
              <LogPanel
                target={{ kind: "job", taskId: job.taskId, jobId: job.jobId }}
              />
            )}
          </Tab>
          <Tab
            eventKey="files"
            title={
              job.started === false ? (
                <span title="The job has not started yet: no files">Files</span>
              ) : (
                "Files"
              )
            }
            disabled={job.started === false}
          >
            {tab === "files" && (
              <FileBrowser
                base={`/api/jobs/${encodeURIComponent(job.taskId)}/${encodeURIComponent(job.jobId)}`}
                rootLabel="job folder"
                path={path}
                onNavigate={onPathChange}
              />
            )}
          </Tab>
        </Tabs>
      </Modal.Body>
      <Modal.Footer>
        <Button variant="secondary" onClick={onHide}>
          Close
        </Button>
      </Modal.Footer>
    </Modal>
  );
};

// The modal of the job named by the route (/.../<task>/<job>[/logs|/files/...]), shown
// once the job is known
export default () => {
  const navigate = useNavigate();
  const route = useAppSelector((state) => state.db.route);
  const jobs = useAppSelector((state) => state.db.jobs);
  const job = route.job ? jobs.byId[route.job.jobId] : undefined;

  // The details are only sent on request
  useEffect(() => {
    if (job) client.job_details(job.jobId, job.taskId);
  }, [job?.jobId]);

  if (!route.job || !job) return null;
  // A job that has not started has no logs nor files: show its details
  const tab = job.started === false ? "details" : route.job.tab;
  return (
    <JobModal
      job={job}
      tab={tab}
      path={route.job.path ?? ""}
      onTabChange={(tab) => navigate({ ...route, job: { ...route.job!, tab } })}
      onPathChange={(path) =>
        navigate({ ...route, job: { ...route.job!, tab: "files", path } })
      }
      onHide={() => navigate({ ...route, job: null })}
    />
  );
};
