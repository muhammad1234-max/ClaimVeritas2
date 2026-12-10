import { createHmac } from "node:crypto";

const loopbackHosts = new Set(["localhost:3000", "127.0.0.1:3000"]);

export function hostedWorkspaceOrigin(headers: Pick<Headers, "get">) {
  const origin = process.env.NEXT_PUBLIC_WORKSPACE_ORIGIN;
  return origin && origin === "https://" + headers.get("host") ? origin : undefined;
}

export function localOwnerCookie(headers: Pick<Headers, "get">, method = "GET") {
  const host = headers.get("host");
  const key = process.env.LOCAL_OWNER_KEY;
  if (process.env.LOCAL_AUTO_UNLOCK !== "true" || !key || key.length < 32 || !host || !loopbackHosts.has(host)) return;
  if (method !== "GET") {
    const site = headers.get("sec-fetch-site");
    if (headers.get("origin") !== `http://${host}` || (site && site !== "same-origin")) return;
  }
  const expiry = String(Math.floor(Date.now() / 1000) + 60);
  const signature = createHmac("sha256", key).update(`session:${expiry}`).digest("base64url");
  return `cv_owner=${expiry}.${signature}`;
}
