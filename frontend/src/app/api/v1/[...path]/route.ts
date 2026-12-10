import { NextRequest } from "next/server";
import { hostedWorkspaceOrigin, localOwnerCookie } from "@/lib/local-owner";

export const maxDuration = 120;

async function proxy(
  request: NextRequest,
  context: { params: Promise<{ path: string[] }> },
) {
  const path = (await context.params).path.join("/");
  const stream = path.endsWith("/events");
  if (
    !/^(investigate|owner\/session|ready|mode|presentation\/art11|runs\/[0-9a-f-]+(?:\/(?:evidence|accounting|events))?|results\/[0-9a-f-]+\/reviews)$/.test(
      path,
    )
  )
    return new Response(null, { status: 404 });
  if ((path === "presentation/art11" || stream) && request.method !== "GET")
    return new Response(null, { status: 405 });
  if (
    request.method === "POST" &&
    request.headers.get("origin") &&
    !["http://localhost:3000", "http://127.0.0.1:3000", process.env.NEXT_PUBLIC_WORKSPACE_ORIGIN].includes(
      request.headers.get("origin")!,
    )
  )
    return new Response(null, { status: 403 });
  try {
    const body = request.method === "POST" ? await request.text() : undefined;
    if (body && body.length > 12000) return new Response(null, { status: 413 });
    const forward = new Headers({ "Content-Type": "application/json" });
    for (const name of ["origin", "last-event-id", "x-claimveritas-progress"]) {
      const value = request.headers.get(name);
      if (value) forward.set(name, value);
    }
    if (path === "investigate" && request.method === "GET") {
      const origin = hostedWorkspaceOrigin(request.headers);
      if (origin) forward.set("origin", origin);
    }
    const grants = request.cookies.getAll().filter(({ name, value }) =>
      (name === "cv_owner" && /^\d{1,12}\.[A-Za-z0-9_-]{43}$/.test(value)) ||
      (/^cv_run_[0-9a-f]{32}$/.test(name) && /^[A-Za-z0-9_-]{43}$/.test(value)),
    );
    const autoOwner = path === "investigate" ? localOwnerCookie(request.headers, request.method) : undefined;
    const cookie = grants.filter(({name}) => !autoOwner || name !== "cv_owner")
      .map(({name, value}) => name + "=" + value);
    if (autoOwner) cookie.push(autoOwner);
    if (cookie.length) forward.set("cookie", cookie.join("; "));
    const response = await fetch(
      `${process.env.BACKEND_URL ?? "http://127.0.0.1:8000"}/api/v1/${path}`,
      {
        method: request.method,
        body,
        headers: forward,
        signal: AbortSignal.any([request.signal, AbortSignal.timeout(stream ? 35000 : 120000)]),
        cache: "no-store",
      },
    );
    const headers = new Headers({
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
    });
    const retryAfter = response.headers.get("retry-after");
    if (retryAfter && /^\d{1,6}$/.test(retryAfter)) headers.set("Retry-After", retryAfter);
    if (path === "investigate" || path === "owner/session") {
      for (const cookie of response.headers.getSetCookie()) headers.append("Set-Cookie", cookie);
    }
    if (response.status === 204) return new Response(null, { status: 204, headers });
    if (stream && response.ok && response.headers.get("Content-Type")?.startsWith("text/event-stream")) {
      headers.set("Content-Type", "text/event-stream; charset=utf-8");
      headers.set("Cache-Control", "no-store, no-transform");
      headers.set("X-Accel-Buffering", "no");
      return new Response(response.body, { status: response.status, headers });
    }
    return new Response(await response.text(), {
      status: response.status,
      headers,
    });
  } catch {
    return Response.json(
      { error: { message: "Local API unavailable or timed out." } },
      { status: 503 },
    );
  }
}
export const GET = proxy;
export const POST = proxy;
