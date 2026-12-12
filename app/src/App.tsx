import React, { useEffect, useRef, useState } from "react";
import { useDispatch } from "react-redux";

import Container from "react-bootstrap/Container";
import Nav from "react-bootstrap/Nav";
import Navbar from "react-bootstrap/Navbar";
import Button from "react-bootstrap/Button";
import Modal from "react-bootstrap/Modal";

import Tasks from "./Tasks";
import TaskGraph from "./TaskGraph";
import Experiments from "./Experiments";
import Services from "./Services";
import ActiveServices from "./ActiveServices";
import ProviderConnection from "./ProviderConnection";
import Warnings from "./Warnings";
import Actions from "./Actions";
import ExperimentFiles from "./ExperimentFiles";
import Orphans from "./Orphans";
import LogViewer from "./LogViewer";
import { ExperimentMenu } from "./ExperimentMenu";

import { useAppSelector, useNavigate } from "./store";
import { actions, jobsKey } from "./reducers";
import client from "./client";
import {
  RESULTS,
  Route,
  View,
  currentLocationRoute,
  formatRoute,
  isScoped,
  linkProps,
  route as viewRoute,
} from "./routes";

// Keeps the browser URL in sync with the route of the store: a navigation
// pushes a history entry, and back/forward shows the entry's route
function useHistory() {
  const dispatch = useDispatch();
  const route = useAppSelector((state) => state.db.route);
  const first = useRef(true);

  useEffect(() => {
    const url = formatRoute(route);
    if (url !== window.location.pathname + window.location.search) {
      // The URL the page was opened with is normalised in place
      if (first.current) window.history.replaceState(null, "", url);
      else window.history.pushState(null, "", url);
    }
    first.current = false;
  }, [route]);

  useEffect(() => {
    const onPop = () => dispatch(actions.navigate(currentLocationRoute()));
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
}

const CONNECTION = {
  connected: { label: "Connected", color: "#2ecc40" },
  connecting: { label: "Connecting…", color: "#ffdc00" },
  disconnected: { label: "Disconnected", color: "#ff4136" },
};

// Connection to the server (only a dot on small screens)
const ConnectionStatus = () => {
  const status = useAppSelector((state) => state.db.connectionStatus);
  const { label, color } = CONNECTION[status] ?? CONNECTION.disconnected;
  return (
    <span className="connection-status small text-light" title={label}>
      <span className="d-none d-sm-inline">{label} </span>
      <span className="connection-dot" style={{ background: color }} />
    </span>
  );
};

export default () => {
  const dispatch = useDispatch();
  const connected = useAppSelector((state) => state.db.connected);
  const connectionStatus = useAppSelector((state) => state.db.connectionStatus);
  const currentExperiment = useAppSelector((state) => state.db.currentExperiment);
  const [showQuitModal, setShowQuitModal] = useState(false);
  const [showLog, setShowLog] = useState(false);
  const route = useAppSelector((state) => state.db.route);
  const view = route.view;
  const navigate = useNavigate();
  useHistory();
  const currentRun = useAppSelector((state) => state.db.currentRun);
  const jobsRequested = useAppSelector((state) => state.db.jobsRequested);
  const experimentsLoaded = useAppSelector((state) => state.db.experimentsLoaded);

  // Jobs are requested for the experiment run shown, when it is first shown
  // (all experiments when none is selected). Waits for the experiments, as
  // the first one is then selected.
  useEffect(() => {
    if (connectionStatus !== "connected" || !experimentsLoaded) return;
    const key = jobsKey(currentExperiment, currentRun);
    const all = currentRun === null && jobsRequested.includes(jobsKey(null, null));
    if (all || jobsRequested.includes(key)) return;
    dispatch(actions.markJobsRequested(key));
    client.request_jobs(currentExperiment, currentRun);
  }, [connectionStatus, experimentsLoaded, currentExperiment, currentRun, jobsRequested]);

  const handleQuit = () => {
    client.quit();
    setShowQuitModal(false);
  };

  // The scoped views keep the shown experiment and run (all the experiments,
  // from their list)
  const routeOf = (view: View): Route => {
    if (!isScoped(view)) return viewRoute(view);
    const scoped = viewRoute(view, route.experiment, route.run);
    return view === "files" ? { ...scoped, path: RESULTS } : scoped;
  };
  const link = (view: View) => linkProps(routeOf(view), navigate);

  const openExperiment = (id: string) => navigate(viewRoute("tasks", id));

  return (
    <>
      <div
        id="clipboard-holder"
        style={{ overflow: "hidden", width: 0, height: 0 }}
      ></div>

      {/* Quit Confirmation Modal */}
      <Modal show={showQuitModal} onHide={() => setShowQuitModal(false)}>
        <Modal.Header closeButton>
          <Modal.Title>Stop Server</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          Are you sure you want to stop the experimaestro server? This will
          terminate the monitoring session.
        </Modal.Body>
        <Modal.Footer>
          <Button variant="secondary" onClick={() => setShowQuitModal(false)}>
            Cancel
          </Button>
          <Button variant="danger" onClick={handleQuit}>
            Stop Server
          </Button>
        </Modal.Footer>
      </Modal>

      <Navbar bg="dark" variant="dark" expand="lg" className="main-menu">
        <Container>
          <a
            className="menu-logo"
            title="Experimaestro"
            aria-label="Experimaestro"
            {...link("experiments")}
          >
            <img src="/favicon.svg" alt="" />
          </a>
          {/* Always shown, also when the menu is collapsed */}
          <div className="d-flex align-items-center gap-2 ms-auto order-lg-1">
            <ConnectionStatus />
            <Button
              variant="outline-light"
              size="sm"
              title="Experimaestro log"
              onClick={() => setShowLog(true)}
            >
              <i className="fas fa-file-lines me-1" />
              Log
            </Button>
            {connected && (
              <Button
                variant="outline-light"
                size="sm"
                onClick={() => setShowQuitModal(true)}
              >
                <i className="fas fa-power-off me-1" />
                Stop
              </Button>
            )}
          </div>
          <Navbar.Toggle aria-controls="basic-navbar-nav" className="ms-2" />
          <Navbar.Collapse id="basic-navbar-nav">
            <Nav className="me-auto" activeKey={isScoped(view) ? "experiments" : view}>
              <Nav.Link eventKey="experiments" {...link("experiments")}>
                Experiments
              </Nav.Link>
              <Nav.Link eventKey="orphans" {...link("orphans")}>
                Orphans
              </Nav.Link>
              <Warnings />
            </Nav>
          </Navbar.Collapse>
        </Container>
      </Navbar>
      {(isScoped(view) || view === "experiments") && (
        <ExperimentMenu view={view} link={link} />
      )}
      <ProviderConnection />
      <ActiveServices />

      {/* Aligned with the menus, but for the graph */}
      <div className={view === "graph" ? undefined : "page"}>
        <Container
          className="mt-2"
          // The graph uses the whole width of the page
          fluid={view === "graph"}
        >
          {view === "experiments" && <Experiments onOpen={openExperiment} />}
          {view === "tasks" && <Tasks />}
          {view === "graph" && <TaskGraph />}
          {view === "services" && <Services />}
          {view === "actions" && <Actions />}
          {view === "files" && <ExperimentFiles />}
          {view === "orphans" && <Orphans />}
        </Container>
      </div>

      {showLog && (
        <LogViewer
          target={{ kind: "experimaestro", title: "experimaestro" }}
          onHide={() => setShowLog(false)}
        />
      )}
    </>
  );
};
