// Experiment dependency graph view, shared by the web UI (TaskGraph) and the
// standalone HTML export (dag-standalone): it only displays what it is given
import React, { useMemo, useState } from "react";
import ReactFlow, {
  Background,
  Controls,
  Edge,
  Handle,
  MarkerType,
  MiniMap,
  Node,
  NodeProps,
  Position,
  ReactFlowProvider,
} from "reactflow";
import "reactflow/dist/style.css";
import dagre from "@dagrejs/dagre";

import "./dag.css";
import { ParamsInspector } from "./ParamsInspector";
import {
  ExperimentGraph,
  GraphNode,
  GraphView,
  Tags,
  ViewParams,
  viewKey,
} from "./types";

// Statuses (scheduler/job_status.py display states), most important first:
// a stack takes the colour of its most important member status
const STATUSES: Array<[string, string]> = [
  ["error", "#c62828"],
  ["running", "#1565c0"],
  ["scheduled", "#00838f"],
  ["ready", "#00838f"],
  ["waiting", "#ef6c00"],
  ["unscheduled", "#757575"],
  ["done", "#2e7d32"],
];
const STATUS_COLOR = new Map(STATUSES);
const UNKNOWN_COLOR = "#9e9e9e";

const LEGEND = ["done", "running", "ready", "waiting", "error", "unscheduled"];

const NODE_W = 220;
const MAX_TAGS = 6;

type Orientation = "LR" | "TB";

type NodeData = {
  // Identifiers of the stacked nodes
  members: string[];
  name: string;
  kind: string;
  count: number;
  tags: Array<[string, string]>;
  // Number of members per status (jobs only)
  statuses: Array<[string, number]>;
  // Mean progress (between 0 and 1) of the running members reporting one
  progress: number | null;
  // Name of the task this configuration is an output of
  outputOf: string | null;
  orientation: Orientation;
  dimmed: boolean;
  selected: boolean;
};

const formatValue = (v: unknown): string =>
  typeof v === "string" ? v : JSON.stringify(v);

const tagList = (tags: Tags): Array<[string, string]> =>
  Object.entries(tags).map(([k, v]) => [k, formatValue(v)]);

const isJob = (node: GraphNode) => node.kind !== "config";

const statusColor = (status: string | undefined) =>
  (status && STATUS_COLOR.get(status)) || UNKNOWN_COLOR;

const OUTPUT_COLOR = "#6a1b9a";

const nodeHeight = (tagCount: number, job: boolean, output: boolean) =>
  34 +
  Math.ceil(Math.min(tagCount, MAX_TAGS + 1) / 2) * 20 +
  (job ? 8 : 0) +
  (output ? 18 : 0);

// The task a configuration is an output of (if any, and in the graph)
const producerOf = (
  node: GraphNode,
  byId: Map<string, GraphNode>,
): GraphNode | undefined => (node.outputOf ? byId.get(node.outputOf) : undefined);

const nodesById = (graph: ExperimentGraph) =>
  new Map(graph.nodes.map((n) => [n.id, n]));

// Progress of the running jobs of a node, in place of its status bar
const ProgressBar = ({ value }: { value: number }) => {
  const pct = Math.round(Math.min(Math.max(value, 0), 1) * 100);
  return (
    <div
      className="xpm-dag-progress"
      role="progressbar"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={pct}
      title={`${pct}%`}
    >
      <span style={{ width: `${pct}%`, background: statusColor("running") }} />
    </div>
  );
};

// Mean progress of the running members that report one (null if none does)
const meanProgress = (
  members: string[],
  statusOf: (jobId: string) => string | undefined,
  progressOf: (jobId: string) => number | undefined,
): number | null => {
  const values = members
    .filter((m) => statusOf(m) === "running")
    .map(progressOf)
    .filter((p): p is number => p !== undefined);
  return values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : null;
};

const DagNode = ({ data }: NodeProps<NodeData>) => {
  const horizontal = data.orientation === "LR";
  const main = data.statuses.length > 0 ? data.statuses[0][0] : undefined;
  const total = data.statuses.reduce((s, [, n]) => s + n, 0);
  const classes = [
    "xpm-dag-node",
    `xpm-dag-${data.kind}`,
    data.outputOf !== null ? "xpm-dag-output" : "",
    data.count > 1 ? "xpm-dag-stacked" : "",
    data.dimmed ? "xpm-dag-dimmed" : "",
    data.selected ? "xpm-dag-selected" : "",
  ];
  return (
    <div
      className={classes.join(" ")}
      style={main ? { borderColor: statusColor(main) } : undefined}
      title={data.name}
      data-members={data.members.join(" ")}
    >
      <Handle type="target" position={horizontal ? Position.Left : Position.Top} />
      <div className="xpm-dag-title">
        <span className="xpm-dag-name">{data.name}</span>
        {data.count > 1 && <span className="xpm-dag-count">×{data.count}</span>}
      </div>
      {data.outputOf !== null && (
        <div className="xpm-dag-output-of" title={`Output of ${data.outputOf}`}>
          ↳ output of {data.outputOf}
        </div>
      )}
      {data.tags.length > 0 && (
        <div className="xpm-dag-tags">
          {data.tags.slice(0, MAX_TAGS).map(([k, v]) => (
            <span key={k} className="xpm-dag-tag" title={`${k}: ${v}`}>
              <span className="xpm-dag-tag-name">{k}</span>
              <span className="xpm-dag-tag-value">{v}</span>
            </span>
          ))}
          {data.tags.length > MAX_TAGS && (
            <span className="xpm-dag-tag">+{data.tags.length - MAX_TAGS}</span>
          )}
        </div>
      )}
      {data.progress !== null ? (
        <ProgressBar value={data.progress} />
      ) : (
        total > 0 && (
          <div className="xpm-dag-statusbar">
            {data.statuses.map(([status, n]) => (
              <span
                key={status}
                title={`${n} ${status}`}
                style={{ flexGrow: n, background: statusColor(status) }}
              />
            ))}
          </div>
        )
      )}
      <Handle
        type="source"
        position={horizontal ? Position.Right : Position.Bottom}
      />
    </div>
  );
};

const nodeTypes = { dag: DagNode };

// Positions of the view nodes (top-left corners), computed with dagre
function layout(
  graph: ExperimentGraph,
  view: GraphView,
  orientation: Orientation,
): Array<{ x: number; y: number; height: number }> {
  const g = new dagre.graphlib.Graph();
  g.setDefaultEdgeLabel(() => ({}));
  g.setGraph({ rankdir: orientation, nodesep: 24, ranksep: 70 });

  const heights = view.nodes.map((vn) => {
    const node = graph.nodes[vn.members[0]];
    return nodeHeight(
      Object.keys(vn.tags ?? node.tags).length,
      isJob(node),
      !!node.outputOf,
    );
  });
  view.nodes.forEach((vn, ix) =>
    g.setNode(String(vn.members[0]), { width: NODE_W, height: heights[ix] }),
  );
  view.edges.forEach(([s, t]) => g.setEdge(String(s), String(t)));
  dagre.layout(g);

  return view.nodes.map((vn, ix) => {
    const pos = g.node(String(vn.members[0]));
    return { x: pos.x - NODE_W / 2, y: pos.y - heights[ix] / 2, height: heights[ix] };
  });
}

// Representatives of the ancestors and descendants of a view node
function lineage(view: GraphView, rep: number): Set<number> {
  const parents = new Map<number, number[]>();
  const children = new Map<number, number[]>();
  view.edges.forEach(([s, t]) => {
    parents.set(t, [...(parents.get(t) ?? []), s]);
    children.set(s, [...(children.get(s) ?? []), t]);
  });
  const found = new Set([rep]);
  for (const next of [parents, children]) {
    const stack = [rep];
    while (stack.length > 0) {
      for (const n of next.get(stack.pop()!) ?? []) {
        if (!found.has(n)) {
          found.add(n);
          stack.push(n);
        }
      }
    }
  }
  return found;
}

export type DagViewProps = {
  graph: ExperimentGraph;
  // null while the view is being computed
  view: GraphView | null;
  params: ViewParams;
  onParamsChange: (params: ViewParams) => void;
  statusOf: (jobId: string) => string | undefined;
  // Progress (between 0 and 1) of a running job, if it reports one
  progressOf?: (jobId: string) => number | undefined;
  // Opens the details of a job (web UI only)
  onOpenJob?: (node: GraphNode) => void;
  error?: string | null;
  height?: string;
};

const Details = ({
  graph,
  members,
  statusOf,
  onOpenJob,
  onClose,
}: {
  graph: ExperimentGraph;
  members: number[];
  statusOf: (jobId: string) => string | undefined;
  onOpenJob?: (node: GraphNode) => void;
  onClose: () => void;
}) => {
  const [activeIdx, setActiveIdx] = useState(0);
  const [isWide, setIsWide] = useState(false);

  // Clamp active index
  const safeIdx = Math.min(Math.max(activeIdx, 0), members.length - 1);
  const activeMember = graph.nodes[members[safeIdx]];
  const activeStatus = isJob(activeMember) ? statusOf(activeMember.id) : undefined;
  const first = graph.nodes[members[0]];
  const producer = useMemo(
    () => producerOf(activeMember, nodesById(graph)),
    [graph, activeMember],
  );

  return (
    <div className={`xpm-dag-details ${isWide ? "xpm-dag-details-wide" : ""}`}>
      <div className="xpm-dag-details-header">
        <strong>{first.name}</strong>
        <span className="xpm-dag-kind">{first.kind}</span>
        {members.length > 1 && <span className="xpm-dag-count">×{members.length}</span>}
        <div className="xpm-dag-header-actions">
          <button
            className="xpm-dag-btn-icon"
            onClick={() => setIsWide(!isWide)}
            title={isWide ? "Narrow panel" : "Widen panel"}
          >
            {isWide ? "⇤" : "⇥"}
          </button>
          <button className="xpm-dag-close" onClick={onClose} title="Close">
            ×
          </button>
        </div>
      </div>

      {members.length > 1 && (
        <div className="xpm-dag-member-tabs">
          {members.map((ix, idx) => {
            const mNode = graph.nodes[ix];
            const mStatus = isJob(mNode) ? statusOf(mNode.id) : undefined;
            return (
              <button
                key={mNode.id}
                className={`xpm-dag-member-tab ${idx === safeIdx ? "active" : ""}`}
                onClick={() => setActiveIdx(idx)}
                title={`${mNode.taskId || mNode.id} (${mStatus || "unknown"})`}
              >
                {mStatus && (
                  <span
                    className="xpm-dag-tab-dot"
                    style={{ background: statusColor(mStatus) }}
                  />
                )}
                #{idx + 1}
              </button>
            );
          })}
        </div>
      )}

      <div className="xpm-dag-member-header">
        {activeStatus && (
          <span
            className="xpm-dag-status"
            style={{ background: statusColor(activeStatus) }}
          >
            {activeStatus}
          </span>
        )}
        <code title={activeMember.id}>{activeMember.id.slice(0, 12)}…</code>
        {onOpenJob && activeMember.taskId && (
          <button className="xpm-dag-open" onClick={() => onOpenJob(activeMember)}>
            details
          </button>
        )}
      </div>

      {activeMember.taskId && (
        <div className="xpm-dag-taskid">{activeMember.taskId}</div>
      )}

      {activeMember.outputOf && (
        <div className="xpm-dag-output-of">
          ↳ output of <strong>{producer?.name ?? "task"}</strong>{" "}
          <code title={activeMember.outputOf}>
            {activeMember.outputOf.slice(0, 12)}…
          </code>
          {onOpenJob && producer?.taskId && (
            <button className="xpm-dag-open" onClick={() => onOpenJob(producer)}>
              details
            </button>
          )}
        </div>
      )}

      <ParamsInspector
        node={activeMember}
        objects={graph.objects}
        status={activeStatus}
        onOpenJob={onOpenJob}
      />
    </div>
  );
};

const Toolbar = ({
  graph,
  params,
  onParamsChange,
  orientation,
  setOrientation,
}: {
  graph: ExperimentGraph;
  params: ViewParams;
  onParamsChange: (params: ViewParams) => void;
  orientation: Orientation;
  setOrientation: (o: Orientation) => void;
}) => (
  <div className="xpm-dag-toolbar">
    {graph.configs.length > 0 && (
      <select
        value={params.config === null ? "" : String(params.config)}
        onChange={(e) =>
          onParamsChange({
            ...params,
            config: e.target.value === "" ? null : Number(e.target.value),
          })
        }
      >
        <option value="">All configurations ({graph.configs.length})</option>
        {graph.configs.map((config, ix) => (
          <option key={ix} value={ix}>
            {tagList(config)
              .map(([k, v]) => `${k}=${v}`)
              .join(", ")}
          </option>
        ))}
      </select>
    )}
    <label>
      <input
        type="checkbox"
        checked={params.tasksOnly}
        onChange={(e) => onParamsChange({ ...params, tasksOnly: e.target.checked })}
      />
      Jobs only
    </label>
    <label>
      <input
        type="checkbox"
        checked={params.stack}
        onChange={(e) => onParamsChange({ ...params, stack: e.target.checked })}
      />
      Stack similar nodes
    </label>
    <button onClick={() => setOrientation(orientation === "LR" ? "TB" : "LR")}>
      {orientation === "LR" ? "Left → right" : "Top → bottom"}
    </button>
    <span className="xpm-dag-legend">
      {LEGEND.map((status) => (
        <span key={status}>
          <span
            className="xpm-dag-swatch"
            style={{ borderColor: statusColor(status) }}
          />
          {status}
        </span>
      ))}
      <span>
        <span className="xpm-dag-swatch xpm-dag-swatch-init" />
        init task
      </span>
      <span>
        <span className="xpm-dag-swatch xpm-dag-swatch-config" />
        configuration
      </span>
      <span>
        <span className="xpm-dag-swatch xpm-dag-swatch-output" />
        task output
      </span>
    </span>
  </div>
);

const noProgress = () => undefined;

const GraphCanvas = ({
  graph,
  view,
  statusOf,
  progressOf,
  selected,
  setSelected,
  orientation,
}: {
  graph: ExperimentGraph;
  view: GraphView;
  statusOf: (jobId: string) => string | undefined;
  progressOf: (jobId: string) => number | undefined;
  selected: number | null;
  setSelected: (rep: number | null) => void;
  orientation: Orientation;
}) => {
  const positions = useMemo(
    () => layout(graph, view, orientation),
    [graph, view, orientation],
  );
  const highlighted = useMemo(
    () => (selected === null ? null : lineage(view, selected)),
    [view, selected],
  );
  const byId = useMemo(() => nodesById(graph), [graph]);
  // View node (representative) of each graph node identifier
  const repOf = useMemo(() => {
    const map = new Map<string, number>();
    view.nodes.forEach((vn) =>
      vn.members.forEach((m) => map.set(graph.nodes[m].id, vn.members[0])),
    );
    return map;
  }, [graph, view]);

  const nodes: Node<NodeData>[] = view.nodes.map((vn, ix) => {
    const rep = vn.members[0];
    const node = graph.nodes[rep];
    const counts = new Map<string, number>();
    if (isJob(node)) {
      vn.members.forEach((m) => {
        const status = statusOf(graph.nodes[m].id) ?? "unknown";
        counts.set(status, (counts.get(status) ?? 0) + 1);
      });
    }
    const order = (s: string) => {
      const i = STATUSES.findIndex(([name]) => name === s);
      return i < 0 ? STATUSES.length : i;
    };
    const members = vn.members.map((m) => graph.nodes[m].id);
    return {
      id: String(rep),
      type: "dag",
      position: { x: positions[ix].x, y: positions[ix].y },
      style: { width: NODE_W },
      data: {
        members,
        name: node.name,
        kind: node.kind,
        count: vn.members.length,
        tags: tagList(vn.tags ?? node.tags),
        statuses: [...counts.entries()].sort((a, b) => order(a[0]) - order(b[0])),
        progress: isJob(node) ? meanProgress(members, statusOf, progressOf) : null,
        outputOf: node.outputOf
          ? (producerOf(node, byId)?.name ?? "a task")
          : null,
        orientation,
        dimmed: highlighted !== null && !highlighted.has(rep),
        selected: rep === selected,
      },
    };
  });

  const edges: Edge[] = view.edges.map(([s, t]) => {
    const active = highlighted !== null && highlighted.has(s) && highlighted.has(t);
    // The task producing the target configuration
    const outputOf = graph.nodes[t].outputOf;
    const output = !!outputOf && repOf.get(outputOf) === s;
    const color = active ? "#1565c0" : output ? OUTPUT_COLOR : "#9e9e9e";
    return {
      id: `${s}-${t}`,
      source: String(s),
      target: String(t),
      markerEnd: { type: MarkerType.ArrowClosed, color },
      label: output ? "output" : undefined,
      labelStyle: output ? { fill: OUTPUT_COLOR, fontSize: 10 } : undefined,
      className: output ? "xpm-dag-edge-output" : undefined,
      style: {
        stroke: color,
        strokeWidth: active || output ? 2 : 1,
        strokeDasharray: output ? "6 3" : undefined,
        opacity: highlighted !== null && !active ? 0.25 : 1,
      },
    };
  });

  return (
    <ReactFlow
      nodes={nodes}
      edges={edges}
      nodeTypes={nodeTypes}
      onNodeClick={(_, n) => setSelected(Number(n.id))}
      onPaneClick={() => setSelected(null)}
      fitView
      minZoom={0.05}
      nodesDraggable={false}
      nodesConnectable={false}
    >
      <Background />
      <Controls showInteractive={false} />
      <MiniMap
        pannable
        zoomable
        nodeColor={(n) => {
          const statuses = (n.data as NodeData).statuses;
          return statuses.length > 0 ? statusColor(statuses[0][0]) : "#cfd8dc";
        }}
      />
    </ReactFlow>
  );
};

export const DagView = ({
  graph,
  view,
  params,
  onParamsChange,
  statusOf,
  progressOf = noProgress,
  onOpenJob,
  error,
  height = "75vh",
}: DagViewProps) => {
  const [orientation, setOrientation] = useState<Orientation>("LR");
  const [selected, setSelected] = useState<number | null>(null);

  const selectedNode =
    view && selected !== null
      ? view.nodes.find((vn) => vn.members[0] === selected)
      : undefined;

  const changeParams = (p: ViewParams) => {
    setSelected(null);
    onParamsChange(p);
  };

  return (
    <div className="xpm-dag" style={{ height }}>
      <Toolbar
        graph={graph}
        params={params}
        onParamsChange={changeParams}
        orientation={orientation}
        setOrientation={setOrientation}
      />
      <div className="xpm-dag-body">
        <div className="xpm-dag-canvas">
          {error ? (
            <div className="xpm-dag-message">{error}</div>
          ) : view === null ? (
            <div className="xpm-dag-message">Loading…</div>
          ) : view.nodes.length === 0 ? (
            <div className="xpm-dag-message">Nothing to display</div>
          ) : (
            // Remounted (and so fitted to the view) when what is shown changes
            <ReactFlowProvider key={`${viewKey(params)}-${orientation}`}>
              <GraphCanvas
                graph={graph}
                view={view}
                statusOf={statusOf}
                progressOf={progressOf}
                selected={selected}
                setSelected={setSelected}
                orientation={orientation}
              />
            </ReactFlowProvider>
          )}
        </div>
        {selectedNode && (
          <Details
            graph={graph}
            members={selectedNode.members}
            statusOf={statusOf}
            onOpenJob={onOpenJob}
            onClose={() => setSelected(null)}
          />
        )}
      </div>
    </div>
  );
};

export default DagView;
