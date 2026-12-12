// Files of a job or experiment run folder (webui/routes/files.py): a folder
// listing and a preview of the selected file (image, JSON, CSV/TSV, text)

import React, { useEffect, useMemo, useState } from "react";
import { Alert, Breadcrumb, Button, Spinner, Table } from "react-bootstrap";
import Papa from "papaparse";
import { JsonView, collapseAllNested, defaultStyles } from "react-json-view-lite";
import "react-json-view-lite/dist/index.css";

import { DateTime } from "luxon";

import { formatBytes } from "./format";

type FileEntry = {
  name: string;
  kind: "dir" | "file";
  size: number;
  mtime: number;
  mime: string | null;
};

// Bytes fetched for a preview (but for images)
const PREVIEW_BYTES = 1024 * 1024;
// Rows of a CSV file shown
const CSV_ROWS = 1000;
// Lines of a JSON lines file shown
const JSONL_LINES = 200;

type PreviewKind = "image" | "json" | "jsonl" | "csv" | "tsv" | "text" | "none";

function extension(name: string): string {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(i + 1).toLowerCase() : "";
}

// How a file is shown, from its type (detected from its content by the
// server) and, for generic types, its name
export function previewKind(name: string, mime: string | null): PreviewKind {
  const ext = extension(name);
  if (ext === "jsonl" || ext === "ndjson" || mime === "application/jsonl") return "jsonl";
  if (ext === "tsv" || mime === "text/tab-separated-values") return "tsv";
  if (ext === "csv" || mime === "text/csv") return "csv";
  if (ext === "json" || mime === "application/json") return "json";
  if (mime?.startsWith("image/")) return "image";
  if (
    mime === null ||
    mime.startsWith("text/") ||
    mime === "inode/x-empty" ||
    mime === "application/x-empty" ||
    /^application\/(x-)?(yaml|xml|javascript|x-sh|x-shellscript|toml)$/.test(mime)
  )
    return "text";
  return "none";
}

function joinPath(folder: string, name: string): string {
  return folder ? `${folder}/${name}` : name;
}

function parentPath(path: string): string {
  const i = path.lastIndexOf("/");
  return i < 0 ? "" : path.slice(0, i);
}

// URL of a request about a path (base may have parameters, e.g. the run)
function requestUrl(base: string, request: "files" | "file", path: string): string {
  const [root, params] = base.split("?");
  return `${root}/${request}?${params ? `${params}&` : ""}path=${encodeURIComponent(path)}`;
}

async function errorOf(res: Response): Promise<string> {
  const body = await res.json().catch(() => ({}));
  return `${res.status} ${body.error ?? res.statusText}`;
}

const Preview = ({
  base,
  path,
  entry,
}: {
  base: string;
  path: string;
  entry: FileEntry;
}) => {
  const kind = previewKind(entry.name, entry.mime);
  const url = requestUrl(base, "file", path);
  const [content, setContent] = useState<{ text: string; size: number } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setContent(null);
    setError(null);
    if (kind === "image" || kind === "none") return;
    let cancelled = false;
    (async () => {
      try {
        const res = await fetch(`${url}&length=${PREVIEW_BYTES}`, {
          credentials: "same-origin",
        });
        if (!res.ok) throw new Error(await errorOf(res));
        const text = await res.text();
        const size = Number(res.headers.get("X-File-Size") ?? text.length);
        if (!cancelled) setContent({ text, size });
      } catch (e) {
        if (!cancelled) setError(String(e instanceof Error ? e.message : e));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [url, kind]);

  const truncated = content !== null && content.size > PREVIEW_BYTES;
  const body = useMemo(
    () => (content ? renderText(kind, content.text, truncated) : null),
    [content, kind, truncated],
  );

  const header = (
    <div className="d-flex align-items-center gap-2 mb-2">
      <strong className="text-break">{entry.name}</strong>
      <span className="text-muted small">
        {formatBytes(entry.size)}
        {entry.mime ? ` · ${entry.mime}` : ""}
      </span>
      <a className="ms-auto small" href={`${url}&download=1`}>
        <i className="fa fa-download" /> Download
      </a>
    </div>
  );

  let shown: React.ReactNode;
  if (error) shown = <Alert variant="danger" data-testid="file-error">{error}</Alert>;
  else if (kind === "image")
    shown = <img src={url} alt={entry.name} style={{ maxWidth: "100%" }} />;
  else if (kind === "none")
    shown = <div className="text-muted">No preview for this type of file</div>;
  else if (content === null) shown = <Spinner animation="border" size="sm" />;
  else
    shown = (
      <>
        {truncated && (
          <div className="text-muted small mb-1">
            Only the first {formatBytes(PREVIEW_BYTES)} are shown
          </div>
        )}
        {body}
      </>
    );

  return (
    <div data-testid="file-preview" data-kind={kind} data-mime={entry.mime ?? ""}>
      {header}
      <div data-testid="file-content" data-loaded={content !== null || error !== null}>
        {shown}
      </div>
    </div>
  );
};

function renderText(kind: PreviewKind, text: string, truncated: boolean): React.ReactNode {
  // A truncated file may end in the middle of a line
  const complete = truncated ? text.slice(0, text.lastIndexOf("\n") + 1) : text;
  switch (kind) {
    case "json":
      if (!truncated) {
        try {
          return (
            <JsonView
              data={JSON.parse(text)}
              shouldExpandNode={collapseAllNested}
              style={defaultStyles}
            />
          );
        } catch {
          // Shown as text
        }
      }
      break;
    case "jsonl": {
      const lines = complete.split("\n").filter((line) => line.trim() !== "");
      try {
        const values = lines.slice(0, JSONL_LINES).map((line) => JSON.parse(line));
        return (
          <>
            {values.map((value, i) => (
              <JsonView
                key={i}
                data={value}
                shouldExpandNode={collapseAllNested}
                style={defaultStyles}
              />
            ))}
            {lines.length > JSONL_LINES && (
              <div className="text-muted small">
                Only the first {JSONL_LINES} lines are shown
              </div>
            )}
          </>
        );
      } catch {
        break;
      }
    }
    case "csv":
    case "tsv": {
      const parsed = Papa.parse<string[]>(complete, {
        preview: CSV_ROWS + 1,
        skipEmptyLines: true,
        delimiter: kind === "tsv" ? "\t" : "",
      });
      const [header, ...rows] = parsed.data;
      if (!header) break;
      return (
        <div style={{ overflow: "auto", maxHeight: "60vh" }}>
          <Table size="sm" striped bordered className="small" data-testid="csv-table">
            <thead>
              <tr>
                {header.map((cell, i) => (
                  <th key={i}>{cell}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, CSV_ROWS).map((row, i) => (
                <tr key={i}>
                  {row.map((cell, j) => (
                    <td key={j}>{cell}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </Table>
          {rows.length > CSV_ROWS && (
            <div className="text-muted small">Only the first {CSV_ROWS} rows are shown</div>
          )}
        </div>
      );
    }
  }
  return (
    <pre className="small border rounded p-2" style={{ maxHeight: "60vh", overflow: "auto" }}>
      {text}
    </pre>
  );
}

type Listing = { folder: string; entries: FileEntry[] };

export const FileBrowser = ({
  base,
  rootLabel,
  path,
  optional,
  onNavigate,
}: {
  // URL of the API of the folder browsed (with its parameters, if any)
  base: string;
  // Name of this folder
  rootLabel: string;
  // Folder or file shown, relative to the folder browsed
  path: string;
  // Folder which may be missing or empty: the whole folder is then shown
  optional?: string;
  onNavigate: (path: string) => void;
}) => {
  const [listing, setListing] = useState<Listing | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  // A file of the folder already listed: no need to list it again
  const known =
    listing !== null &&
    listing.folder === parentPath(path) &&
    listing.entries.some(
      (e) => e.kind === "file" && joinPath(listing.folder, e.name) === path,
    );

  useEffect(() => {
    if (known) return;
    let cancelled = false;
    const list = (folder: string) =>
      fetch(requestUrl(base, "files", folder), { credentials: "same-origin" });
    (async () => {
      setError(null);
      try {
        let folder = path;
        let res = await list(folder);
        if (res.status === 400 && path) {
          // A file: list its folder
          folder = parentPath(path);
          res = await list(folder);
        }
        const missing = path !== "" && path === optional && res.status === 404;
        if (missing) {
          folder = "";
          res = await list(folder);
        }
        if (!res.ok) throw new Error(await errorOf(res));
        let entries: FileEntry[] = await res.json();
        if (folder !== "" && folder === optional && entries.length === 0) {
          folder = "";
          res = await list(folder);
          if (!res.ok) throw new Error(await errorOf(res));
          entries = await res.json();
        }
        if (!cancelled) setListing({ folder, entries });
      } catch (e) {
        if (!cancelled) {
          setListing(null);
          setError(String(e instanceof Error ? e.message : e));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [base, path, optional, reload]);

  const folder = listing?.folder ?? "";
  const selected =
    listing && path !== listing.folder
      ? listing.entries.find(
          (e) => e.kind === "file" && joinPath(listing.folder, e.name) === path,
        )
      : undefined;
  // The whole folder is shown instead of the optional one
  const fallback =
    listing !== null && path !== "" && path === optional && folder === "" && !selected;
  const crumbs = folder ? folder.split("/") : [];

  return (
    <div className="mt-2">
      <div className="d-flex align-items-center">
        <Breadcrumb className="mb-0 flex-grow-1" data-testid="file-breadcrumb">
          <Breadcrumb.Item active={crumbs.length === 0} onClick={() => onNavigate("")}>
            <i className="fa fa-folder" /> {rootLabel}
          </Breadcrumb.Item>
          {crumbs.map((name, i) => (
            <Breadcrumb.Item
              key={i}
              active={i === crumbs.length - 1}
              onClick={() => onNavigate(crumbs.slice(0, i + 1).join("/"))}
            >
              {name}
            </Breadcrumb.Item>
          ))}
        </Breadcrumb>
        <Button
          size="sm"
          variant="outline-secondary"
          title="Refresh"
          onClick={() => {
            setListing(null);
            setReload((n) => n + 1);
          }}
        >
          <i className="fa fa-sync" />
        </Button>
      </div>
      {error && (
        <Alert variant="danger" className="mt-2" data-testid="file-error">
          {error}
        </Alert>
      )}
      {fallback && (
        <div className="text-muted small mt-2" data-testid="file-fallback">
          No files in <code>{optional}</code>: showing the {rootLabel}
        </div>
      )}
      {listing && (
        <div className="row mt-2">
          <div className={selected ? "col-md-4" : "col-12"}>
            <div style={{ maxHeight: "65vh", overflow: "auto" }}>
              <Table size="sm" hover className="small" data-testid="file-list">
                <tbody>
                  {folder && (
                    <tr role="button" onClick={() => onNavigate(parentPath(folder))}>
                      <td colSpan={3}>
                        <i className="fa fa-level-up-alt" /> ..
                      </td>
                    </tr>
                  )}
                  {listing.entries.map((entry) => {
                    const entryPath = joinPath(folder, entry.name);
                    return (
                      <tr
                        key={entry.name}
                        role="button"
                        data-testid="file-entry"
                        data-name={entry.name}
                        data-kind={entry.kind}
                        className={entryPath === path ? "table-active" : undefined}
                        onClick={() => onNavigate(entryPath)}
                      >
                        <td className="text-break">
                          <i
                            className={`fa ${entry.kind === "dir" ? "fa-folder" : "fa-file"} me-1`}
                          />
                          {entry.name}
                        </td>
                        <td className="text-muted text-end text-nowrap">
                          {entry.kind === "file" ? formatBytes(entry.size) : ""}
                        </td>
                        {!selected && (
                          <td className="text-muted text-nowrap">
                            {DateTime.fromSeconds(entry.mtime).toFormat("yyyy-LL-dd HH:mm")}
                          </td>
                        )}
                      </tr>
                    );
                  })}
                  {listing.entries.length === 0 && (
                    <tr>
                      <td className="text-muted">Empty folder</td>
                    </tr>
                  )}
                </tbody>
              </Table>
            </div>
          </div>
          {selected && (
            <div className="col-md-8">
              <Preview base={base} path={path} entry={selected} />
            </div>
          )}
        </div>
      )}
    </div>
  );
};
