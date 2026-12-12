// Files of the run shown (the current one by default), from its results

import React from "react";

import { FileBrowser } from "./FileBrowser";
import { RESULTS } from "./routes";
import { useAppSelector, useNavigate } from "./store";
import { DocLink } from "./ui/DocLink";

const ExperimentFiles: React.FC = () => {
  const navigate = useNavigate();
  const route = useAppSelector((s) => s.db.route);
  const experiment = route.experiment;
  // The current run, when shown (a relaunch changes it)
  const currentRunId = useAppSelector((s) =>
    experiment ? s.db.experiments.byId[experiment]?.current_run_id : null,
  );
  const run = route.run ?? currentRunId;
  const params = run ? `?runId=${encodeURIComponent(run)}` : "";
  const base = `/api/experiments/${encodeURIComponent(experiment ?? "")}${params}`;

  return (
    <div className="mt-3">
      <h5 className="mb-3">
        Files
        <DocLink page="interfaces.html" />
      </h5>
      {experiment === null ? (
        <p className="text-muted">Select an experiment to browse its files.</p>
      ) : (
        <FileBrowser
          // Another run: nothing is kept from the files of the former one
          key={base}
          base={base}
          rootLabel="run folder"
          path={route.path ?? ""}
          optional={RESULTS}
          onNavigate={(path) => navigate({ ...route, path })}
        />
      )}
    </div>
  );
};

export default ExperimentFiles;
