import "server-only";
import { cookies, headers } from "next/headers";
import { hostedWorkspaceOrigin, localOwnerCookie } from "./local-owner";

export async function readBackend(path: string, runId?: string) {
  const backend = process.env.BACKEND_URL ?? "http://127.0.0.1:8000";
  const name = runId ? "cv_run_" + runId.replaceAll("-", "").toLowerCase() : path === "investigate" ? "cv_owner" : "";
  const token = name ? (await cookies()).get(name)?.value : undefined;
  const validToken = name === "cv_owner" ? /^\d{1,12}\.[A-Za-z0-9_-]{43}$/ : /^[A-Za-z0-9_-]{43}$/;
  const workspaceHeaders = path === "investigate" ? await headers() : undefined;
  const cookie = (workspaceHeaders ? localOwnerCookie(workspaceHeaders) : undefined) ??
    (token && validToken.test(token) ? name + "=" + token : undefined);
  const origin = workspaceHeaders ? hostedWorkspaceOrigin(workspaceHeaders) : undefined;
  try {
    const response = await fetch(backend + "/api/v1/" + path, {
      cache: "no-store",
      signal: AbortSignal.timeout(6500),
      headers: {...(cookie && {Cookie: cookie}), ...(origin && {Origin: origin})},
    });
    return { status: response.status, data: response.ok ? await response.json() as unknown : undefined, scoped: Boolean(token) };
  } catch {
    return { status: 503, data: undefined };
  }
}
