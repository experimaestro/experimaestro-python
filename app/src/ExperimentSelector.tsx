import React from "react";
import Form from "react-bootstrap/Form";
import { useAppSelector, useNavigate } from "./store";
import { RESULTS, isScoped } from "./routes";

export const ExperimentSelector: React.FC = () => {
  const navigate = useNavigate();
  const route = useAppSelector((state) => state.db.route);
  const experiments = useAppSelector((state) => state.db.experiments);
  // All the experiments when null (also with their list)
  const experiment = route.experiment;

  // Nothing to select: only the name of what is shown
  if (experiments.ids.length <= 1) {
    return <strong>{experiment ?? "All experiments"}</strong>;
  }

  const handleChange = (event: React.ChangeEvent<HTMLSelectElement>) => {
    const value = event.target.value;
    navigate({
      ...route,
      // From the list of experiments: its jobs
      view: isScoped(route.view) ? route.view : "tasks",
      experiment: value === "" ? null : value,
      run: null,
      job: null,
      // The files of another experiment: from its results
      path: route.view === "files" ? RESULTS : undefined,
    });
  };

  // Helper to get experiment status color
  const getExperimentStatus = (expId: string): "success" | "warning" | "danger" => {
    const exp = experiments.byId[expId];
    if (exp.failed_jobs > 0) return "danger";
    if (exp.finished_jobs < exp.total_jobs) return "warning";
    return "success";
  };

  return (
    <Form.Select
      value={experiment ?? ""}
      onChange={handleChange}
      style={{ width: "auto", maxWidth: "100%" }}
      size="sm"
      title="Experiment"
    >
      <option value="">All experiments</option>
      {experiments.ids.map((expId) => {
        const exp = experiments.byId[expId];
        const status = getExperimentStatus(expId);
        const icon = status === "danger" ? "❌" : status === "warning" ? "⏳" : "✓";
        return (
          <option key={expId} value={expId}>
            {icon} {exp.experiment_id} ({exp.finished_jobs}/{exp.total_jobs} jobs)
          </option>
        );
      })}
    </Form.Select>
  );
};
