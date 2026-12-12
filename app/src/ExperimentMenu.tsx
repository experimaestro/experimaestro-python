// Menu of the experiment shown (or of all of them, also with their list), below
// the main menu: the experiment and its run, then the pages about them

import React from "react";

import Container from "react-bootstrap/Container";
import Nav from "react-bootstrap/Nav";
import Navbar from "react-bootstrap/Navbar";

import { ExperimentSelector } from "./ExperimentSelector";
import { RunSelector } from "./RunSelector";
import { ScopedView, View, linkProps } from "./routes";
import { useAppSelector } from "./store";

const PAGES: [ScopedView, string][] = [
  ["tasks", "Jobs"],
  ["graph", "Graph"],
  ["services", "Services"],
  ["actions", "Actions"],
  ["files", "Files"],
];

export const ExperimentMenu: React.FC<{
  // No page is active with the list of experiments
  view: View;
  // Link to a page, for the experiment and run shown
  link: (view: ScopedView) => ReturnType<typeof linkProps>;
}> = ({ view, link }) => {
  const experiment = useAppSelector((s) => s.db.route.experiment);
  return (
    <Navbar bg="light" className="experiment-menu border-bottom py-1">
      <Container className="flex-wrap justify-content-start gap-2">
        <ExperimentSelector />
        {experiment !== null && <RunSelector />}
        <Nav activeKey={view}>
          {PAGES.map(([page, label]) => {
            // There is no folder for all the experiments
            const disabled = page === "files" && experiment === null;
            return (
              <Nav.Item
                key={page}
                title={disabled ? "Select an experiment to browse its files" : undefined}
              >
                <Nav.Link eventKey={page} disabled={disabled} {...(disabled ? {} : link(page))}>
                  {label}
                </Nav.Link>
              </Nav.Item>
            );
          })}
        </Nav>
      </Container>
    </Navbar>
  );
};
