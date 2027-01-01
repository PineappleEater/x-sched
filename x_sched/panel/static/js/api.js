/* Requests to the server of the dashboard. */

/* A request that changes something needs a token, and the answer to it brings the next one. */
let token = "";

async function send(path, options) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const body = await response.json().catch(() => ({}));
  if (typeof body.token === "string") token = body.token;
  return { response, body };
}

function result({ response, body }) {
  if (!response.ok) throw new Error(body.error || "HTTP " + response.status);
  return body;
}

export const getJson = async (path, timeoutMs = 4000) => result(await send(path, { signal: AbortSignal.timeout(timeoutMs) }));

export async function postJson(path, body) {
  const post = async () => {
    if (!token) await getJson("/api/write-token");
    return send(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Policy-Token": token }, body: JSON.stringify(body) });
  };
  let reply = await post();
  if (reply.response.status === 403) reply = await post(); // the token was too old; the refusal has cleared it
  return result(reply);
}
