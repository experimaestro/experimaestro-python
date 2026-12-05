import { DateTime } from "luxon";

/** Format an ISO timestamp as a short "yyyy-LL-dd HH:mm" string. */
export function formatShortDate(t?: string | null): string {
  if (!t) return "—";
  const d = DateTime.fromISO(t);
  return d.isValid ? d.toFormat("yyyy-LL-dd HH:mm") : "—";
}

/** Format an ISO timestamp with full date/time. */
export function formatFullDate(t?: string | null): string {
  if (!t) return "N/A";
  const d = DateTime.fromISO(t);
  return d.isValid ? d.toLocaleString(DateTime.DATETIME_FULL_WITH_SECONDS) : "N/A";
}

/** How long ago: "just now", "5 min ago", "2 h ago", "3 d ago" (ui/dates.py) */
export function formatRelative(t?: string | null, now: DateTime = DateTime.now()): string {
  if (!t) return "—";
  const d = DateTime.fromISO(t);
  if (!d.isValid) return "—";
  const minutes = Math.floor(now.diff(d, "minutes").minutes);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 48 * 60) return `${Math.floor(minutes / 60)} h ago`;
  return `${Math.floor(minutes / (24 * 60))} d ago`;
}

/** When a run started: "Started 2026-12-03 09:42 (2 h ago)" (ui/dates.py) */
export function formatRunStarted(t?: string | null, now?: DateTime): string {
  if (!t || !DateTime.fromISO(t).isValid) return "Start unknown";
  return `Started ${formatShortDate(t)} (${formatRelative(t, now)})`;
}

/**
 * A run id that is its start time (yyyyMMdd_HHmmss, with an optional
 * ".N" suffix), shown as "yyyy-LL-dd HH:mm:ss[.N]"; null for other ids
 */
export function formatTimestampRunId(id: string): string | null {
  const m = id.match(/^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(\..+)?$/);
  if (!m) return null;
  return `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}:${m[6]}${m[7] ?? ""}`;
}

/**
 * Human-readable duration between start and end (or now if still running).
 * Returns "—" when there is no start time.
 */
export function formatDuration(start?: string | null, end?: string | null): string {
  if (!start) return "—";
  const s = DateTime.fromISO(start);
  if (!s.isValid) return "—";
  const e = end ? DateTime.fromISO(end) : DateTime.now();
  const secs = e.diff(s, "seconds").seconds;
  if (isNaN(secs) || secs < 0) return "—";
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  const sec = Math.floor(secs % 60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

/** Format a CO₂ figure given in kilograms (g below 1 kg). */
export function formatCO2(kg?: number | null): string {
  if (kg == null || kg <= 0) return "—";
  if (kg < 1) return `${(kg * 1000).toFixed(1)} g`;
  return `${kg.toFixed(2)} kg`;
}

export function formatBytes(n: number): string {
  if (!n) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}
