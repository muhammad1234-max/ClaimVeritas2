"use client";
import { FormEvent, useEffect, useRef, useState } from "react";
import type { components } from "@/lib/api.generated";
type Run = components["schemas"]["RunResponse"];
type HistoricalRun = components["schemas"]["ScopedResponse"];
type Result = components["schemas"]["AtomicResult"];
type Availability = components["schemas"]["InvestigationAvailability"];
type ProviderBudget = components["schemas"]["ProviderBudget"];
const providerLabels = {groq: "Groq", gemini: "Gemini", openrouter: "OpenRouter"};
const budgetNumber = new Intl.NumberFormat("en-US");
const availabilityTimeout = 75_000;
const admissionTimeout = 60_000;
const verdicts = [
  "SUPPORTED",
  "CONTRADICTED",
  "INSUFFICIENT_EVIDENCE",
  "NEEDS_REVIEW",
] as const;
const examples = [
  "Do high-risk AI systems need to record events throughout their lifetime?",
  "When should I prepare technical documentation for a high-risk AI system?",
  "What human oversight would apply if my hiring tool is classified as high-risk?",
];
const fallbackLabels = new Map([
  ["gemini:gemini-3.5-flash-lite", "Gemini"],
  ["openrouter:nvidia/nemotron-3.5-super-vl:free", "OpenRouter (free Nemotron)"],
]);
const hostedModels = ["openai:gpt-6.1-sol", "groq:openai/gpt-oss-120b", ...Array.from(fallbackLabels.keys())];

function rememberRun(id: string) {
  const url = new URL(window.location.href);
  url.searchParams.delete("case");
  url.searchParams.set("run", id);
  window.history.replaceState(null, "", url);
}

export function parseRun(value: unknown): Run {
  return parseDisplayRun(value, false) as Run;
}
export function parseHistoricalRun(value: unknown): HistoricalRun {
  return parseDisplayRun(value, true) as HistoricalRun;
}
function parseDisplayRun(value: unknown, historical: boolean): Run | HistoricalRun {
  const run = value as Run | HistoricalRun;
  if (
    !run ||
    typeof run.run_id !== "string" ||
    !(historical
      ? ["openai:gpt-6.1-sol"]
      : [
          "offline-g6-fixture",
          "offline-scripted-mock",
          "offline-openai-application-gpt-6.1-sol",
          ...hostedModels,
        ]
    ).includes(run.model_id) ||
    (historical
      ? run.assessment_mode !== "hosted" ||
        run.run_id !== "a93313c1-0a16-48d2-ab8a-f2850d89b7a6" ||
        run.status !== "completed"
      : hostedModels.includes(run.model_id)
        ? run.assessment_mode !== "hosted"
        : run.assessment_mode !== undefined && run.assessment_mode !== "mock") ||
    !["running", "completed", "failed"].includes(run.status) ||
    typeof run.document_version !== "string" ||
    !/^[a-f0-9]{64}$/.test(run.corpus_sha256) ||
    (run.trace !== undefined &&
      (!Array.isArray(run.trace) ||
        run.trace.length > 5000 ||
        run.trace.some(
          (event) =>
            !event ||
            typeof event.node !== "string" ||
            typeof event.operation !== "string" ||
            typeof event.status !== "string",
        ))) ||
    !Array.isArray(run.atomic_results) ||
    (run.status === "completed" && !run.atomic_results.length) ||
    run.atomic_results.length > 5
  )
    throw new Error("Invalid API result.");
  for (const result of run.atomic_results) {
    if (
      !verdicts.includes(result.machine_verdict) ||
      typeof result.result_id !== "string" ||
      !Number.isInteger(result.retry_count) ||
      result.retry_count < 0 ||
      result.retry_count > 1 ||
      typeof result.atomic_claim !== "string" ||
      typeof result.reasoning !== "string" ||
      !Array.isArray(result.evidence) ||
      !Array.isArray(result.review_history)
    )
      throw new Error("Invalid claim response.");
    for (const e of result.evidence) {
      if (
        e.verified !== true ||
        e.document_version !== run.document_version ||
        typeof e.quote !== "string" ||
        !e.quote.trim() ||
        !Number.isInteger(e.start) ||
        !Number.isInteger(e.end) ||
        e.start < 0 ||
        e.end - e.start !== Array.from(e.quote).length ||
        !e.canonical_section_id.startsWith(run.document_version + ":") ||
        !Array.isArray(e.retrieval_path) ||
        e.retrieval_path.length > 128 ||
        e.retrieval_path.filter((p) => (p.kind ?? "reference") === "reference")
          .length > 2 ||
        !e.source_url.startsWith(
          "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng#",
        )
      )
        throw new Error("Invalid evidence response.");
      let previousTarget: string | undefined;
      for (const step of e.retrieval_path) {
        if (
          !step ||
          !["reference", "containment"].includes(step.kind ?? "reference") ||
          step.verified !== true ||
          typeof step.from_section_id !== "string" ||
          typeof step.to_section_id !== "string" ||
          !step.from_section_id.startsWith(run.document_version + ":") ||
          !step.to_section_id.startsWith(run.document_version + ":") ||
          (previousTarget !== undefined &&
            step.from_section_id !== previousTarget)
        )
          throw new Error("Invalid retrieval path.");
        previousTarget = step.to_section_id;
      }
      if (
        previousTarget !== undefined &&
        previousTarget !== e.canonical_section_id
      )
        throw new Error("Incorrect evidence attribution.");
    }
    if (result.answer && (!result.answer.interpretation ||
      typeof result.answer.unresolved !== "string" || typeof result.answer.clarification !== "string" ||
      [result.answer.direct, result.answer.conditions].some(statement => statement &&
        (typeof statement.text !== "string" || !Array.isArray(statement.evidence_ids) ||
          !statement.evidence_ids.length || statement.evidence_ids.some(id => !/^e[12]$/.test(id) ||
            !result.evidence[Number(id.slice(1)) - 1]))))) throw new Error("Invalid answer citations.");
  }
  return run;
}
class ApiResponseError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

export async function api(path: string, body?: unknown, timeoutMs = 125000, signal?: AbortSignal): Promise<unknown> {
  const response = await fetch("/api/v1/" + path, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      "Content-Type": "application/json",
      ...(path === "verify" ? { "X-ClaimVeritas-Progress": "1" } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: signal ? AbortSignal.any([signal, AbortSignal.timeout(timeoutMs)]) : AbortSignal.timeout(timeoutMs),
    cache: "no-store",
  });
  if (!response.ok) {
    let message =
      response.status === 404
        ? "Result not found."
        : "The investigation service could not respond.";
    try {
      const problem = await response.json();
      if (
        typeof problem?.error?.message === "string" &&
        problem.error.message.length <= 600
      )
        message = problem.error.message;
    } catch {
      /* A non-JSON failure retains the safe fallback. */
    }
    const retryAfter = response.headers.get("retry-after");
    if (response.status === 429 && retryAfter && /^\d{1,6}$/.test(retryAfter)) {
      const retryAt = new Date(Math.ceil((Date.now() + Number(retryAfter) * 1000) / 60000) * 60000);
      message += ` You can try again at ${retryAt.toLocaleString([], {
        month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
      })}.`;
    }
    throw new ApiResponseError(message, response.status);
  }
  return response.status === 204 ? null : response.json();
}

export async function waitForRun(
  initial: Run,
  observe: (run: Run) => void,
  options: {
    milliseconds: number;
    interval: number;
    progress?: (message: string) => void;
    signal?: AbortSignal;
  } = { milliseconds: 345000, interval: 3000 },
) {
  let current = initial;
  let readImmediately = false;
  const deadline = Date.now() + options.milliseconds;
  if (current.status === "running" && options.progress && typeof EventSource !== "undefined") {
    readImmediately = await observeEvents(initial.run_id, options.progress, options.signal);
    options.signal?.throwIfAborted();
    if (!readImmediately) {
      options.progress("Live updates unavailable. Checking saved run status.");
    }
  }
  while (current.status === "running") {
    options.signal?.throwIfAborted();
    if (Date.now() >= deadline)
      throw new Error("Polling deadline reached. Load the saved run; do not resubmit.");
    if (!readImmediately)
      await new Promise((resolve) => setTimeout(resolve, Math.min(options.interval, deadline - Date.now())));
    readImmediately = false;
    const remaining = deadline - Date.now();
    if (remaining <= 0)
      throw new Error("Polling deadline reached. Load the saved run; do not resubmit.");
    try {
      current = parseRun(await api(
        "runs/" + encodeURIComponent(current.run_id), undefined, Math.min(45000, remaining), options.signal,
      ));
    } catch (error) {
      options.signal?.throwIfAborted();
      const transient = error instanceof ApiResponseError
        ? error.status >= 500 || error.status === 408
        : error instanceof TypeError || (error instanceof DOMException && error.name === "TimeoutError");
      if (!transient) throw error;
      options.progress?.("Reconnecting to check your saved investigation…");
      continue;
    }
    observe(current);
  }
  return current;
}

const stageLabels: Record<string, string> = {
  decompose: "Interpreting your question or claim",
  retrieve: "Searching the legal corpus",
  follow_references: "Following audited references",
  select_and_verify_spans: "Selecting and verifying quotations",
  assess_evidence: "Assessing the evidence and preparing your answer",
  reformulate: "Refining the search",
  mark_review: "Flagging for human review",
  finalize: "Saving the result",
};

function observeEvents(runId: string, progress: (message: string) => void, signal?: AbortSignal) {
  return new Promise<boolean>(resolve => {
    if (signal?.aborted) { resolve(false); return; }
    const events = new EventSource("/api/v1/runs/" + encodeURIComponent(runId) + "/events");
    let cursor = -1;
    let failures = 0;
    const timeout = setTimeout(() => close(false), 315000);
    const abort = () => close(false);
    function close(terminal: boolean) {
      events.close();
      clearTimeout(timeout);
      signal?.removeEventListener("abort", abort);
      resolve(terminal);
    }
    const handle = (message: MessageEvent) => {
      let event;
      try { event = JSON.parse(message.data); } catch { return; }
      if (!event || event.run_id !== runId || !Number.isSafeInteger(event.id) || event.id <= cursor) return;
      cursor = event.id;
      if (event.type === "run.terminal" && ["completed", "failed"].includes(event.status)) {
        close(true);
      } else if (event.type === "stage" && event.status === "started" && Object.hasOwn(stageLabels, event.stage)) {
        progress(stageLabels[event.stage] + "…");
      }
    };
    events.addEventListener("stage", handle);
    events.addEventListener("run.terminal", handle);
    events.onopen = () => { failures = 0; };
    events.onerror = () => {
      failures += 1;
      if (failures >= 3 || events.readyState === EventSource.CLOSED) close(false);
      else progress("Reconnecting to the investigation…");
    };
    signal?.addEventListener("abort", abort, { once: true });
  });
}
function Review({
  result,
  refresh,
}: {
  result: Result;
  refresh: () => Promise<void>;
}) {
  const [verdict, setVerdict] = useState(
    result.review_decision?.final_verdict ?? result.machine_verdict,
  );
  const [note, setNote] = useState("");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  async function save(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    try {
      await api(`results/${result.result_id}/reviews`, {
        final_verdict: verdict,
        note,
      });
      await refresh();
      setStatus("Review saved.");
      setNote("");
    } catch {
      setStatus("Review failed. Check whether reviewer writes are enabled.");
    } finally {
      setBusy(false);
    }
  }
  return (
    <details>
      <summary>
        Local reviewer decision · {(result.review_history ?? []).length} saved
      </summary>
      <p>Original suggestion · {result.machine_verdict}</p>
      <form onSubmit={save}>
        <label>
          Reviewer verdict
          <select
            value={verdict}
            onChange={(e) => setVerdict(e.target.value as typeof verdict)}
          >
            {verdicts.map((v) => (
              <option key={v}>{v}</option>
            ))}
          </select>
        </label>
        <label>
          Note
          <textarea
            value={note}
            onChange={(e) => setNote(e.target.value)}
            maxLength={1000}
            rows={3}
          />
        </label>
        <button disabled={busy}>{busy ? "Saving…" : "Save review"}</button>
        <p role="status">{status}</p>
      </form>
      {(result.review_history ?? []).map((r) => (
        <p key={r.review_id}>
          {r.final_verdict} · {r.note || "No note"} · {r.created_at}
        </p>
      ))}
    </details>
  );
}
function assessmentConfidence(result: Result): string {
  const assessment = result.workflow_metadata?.assessment;
  if (assessment && typeof assessment === "object" && "confidence" in assessment &&
      ["adequate", "uncertain"].includes(String(assessment.confidence)))
    return String(assessment.confidence);
  return "not recorded";
}

function downloadInvestigation(run: Run) {
  const document = {
    run_id: run.run_id,
    original_input: run.input_text,
    corpus_edition: run.document_version,
    corpus_sha256: run.corpus_sha256,
    execution_mode: run.assessment_mode,
    model_id: run.model_id,
    mock_scenario: run.mock_scenario,
    completed_at: run.completed_at,
    results: run.atomic_results.map(result => ({
      claim: result.atomic_claim,
      machine_verdict: result.machine_verdict,
      answer: result.answer ?? undefined,
      explanation: result.answer ? undefined : result.reasoning,
      needs_review: result.needs_review,
      review_history: result.review_history,
      evidence: result.evidence.filter(evidence => evidence.verified),
    })),
    limitations: "Limited to the pinned official English EU AI Act subset. This is not legal advice or compliance certification.",
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(document, null, 2)], {type: "application/json"}));
  const link = window.document.createElement("a");
  link.href = url;
  link.download = `claimveritas-${run.run_id}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function AnswerStatement({ statement, result }: { statement: components["schemas"]["GroundedStatement"]; result: Result }) {
  return <>{statement.text}{" "}{statement.evidence_ids.map(id => {
    const index = Number(id.slice(1));
    return <a className="inline-citation" key={id} href={`#evidence-${result.result_id}-${index}`}
      aria-label={`Evidence ${index}, ${result.evidence[index - 1].canonical_section_id.split(":").at(-1)}`}>[{index}]</a>;
  })}</>;
}
export function ResultCards({
  run,
  refresh,
  readOnly = false,
}: {
  run: Pick<Run, "atomic_results" | "assessment_mode">;
  refresh: () => Promise<void>;
  readOnly?: boolean;
}) {
  return (
    <section aria-label="Claim results">
      {run.atomic_results.map((result) => (
        <article key={result.result_id}>
          <span className={`badge ${result.machine_verdict.toLowerCase()}`}>
            {result.machine_verdict.replaceAll("_", " ")}
          </span>
          <h2>{result.atomic_claim}</h2>
          <p className="metadata">Assessment confidence · {assessmentConfidence(result)} · Review requested · {result.needs_review ? "yes" : "no"}</p>
          {result.answer ? <div className="grounded-answer">
            <h3>Answer</h3>
            {result.answer.direct && <p><AnswerStatement statement={result.answer.direct} result={result} /></p>}
            {result.answer.conditions && <p><strong>Conditions.</strong>{" "}<AnswerStatement statement={result.answer.conditions} result={result} /></p>}
            {result.answer.unresolved && <p>{result.answer.unresolved}</p>}
            {result.answer.clarification && <p className="metadata">{result.answer.clarification}</p>}
            {result.answer.interpretation.target && <details><summary>Investigation target</summary><p>{result.answer.interpretation.target}</p></details>}
          </div> : <>
            {(readOnly || run.assessment_mode === "hosted") && <p className="metadata">Model assessment explanation · not a source quotation</p>}
            <p>{result.reasoning}</p>
          </>}
          {result.needs_review && <p>Human review requested</p>}
          {!result.evidence.length && <p>No verified evidence available.</p>}
          {result.evidence
            .filter((e) => e.verified === true)
            .map((e, i) => (
              <section className="evidence" key={i} id={`evidence-${result.result_id}-${i + 1}`} tabIndex={-1}>
                <div className="evidence-heading"><strong>{result.answer && `[${i + 1}] `}{e.canonical_section_id.split(":").at(-1)}</strong><span className="verified"><i /> Source verified</span></div>
                <p className="metadata">Quotation checked against source{e.role ? ` · ${e.role}` : ""}</p>
                <blockquote>{e.quote}</blockquote>
                <a href={e.source_url} target="_blank" rel="noreferrer">
                  Open official source ↗
                </a>
                <details>
                  <summary>Citation details</summary>
                  <p className="metadata">
                    {e.document_version} · offsets [{e.start}, {e.end}) ·{" "}
                    {e.retrieval_method}
                  </p>
                  {e.retrieval_path.length ? (
                    e.retrieval_path.map((p, n) => (
                      <p key={n}>
                        {p.kind ?? "reference"} · {p.from_section_id} →{" "}
                        {p.to_section_id}
                        {p.reference_id && (
                          <span className="metadata">
                            {" "}
                            · occurrence {p.reference_id}
                          </span>
                        )}
                      </p>
                    ))
                  ) : (
                    <p>Initial retrieval result.</p>
                  )}
                  <button
                    onClick={() =>
                      navigator.clipboard.writeText(
                        `${e.canonical_section_id} ${e.source_url}`,
                      )
                    }
                  >
                    Copy citation
                  </button>
                  {" "}<button onClick={() => navigator.clipboard.writeText(e.quote)}>
                    Copy exact quotation
                  </button>
                </details>
              </section>
            ))}
          {readOnly ? (
            <p className="metadata">Historical record · reviewer editing is unavailable in this view.</p>
          ) : (
            <Review result={result} refresh={refresh} />
          )}
          <p className="metadata">Retrieval retries · {result.retry_count}/1</p>
        </article>
      ))}
    </section>
  );
}
function Elapsed({ started }: { started: string }) {
  const [seconds, setSeconds] = useState<number | null>(null);
  useEffect(() => {
    const update = () => setSeconds(Math.max(0, Math.floor((Date.now() - Date.parse(started)) / 1000)));
    update();
    const timer = setInterval(update, 1000);
    return () => clearInterval(timer);
  }, [started]);
  return typeof seconds === "number" && Number.isFinite(seconds)
    ? <span className="metadata" aria-live="off">{seconds} s elapsed</span>
    : null;
}

export function ResultArea({
  busy,
  error,
  run,
  refresh,
  readOnly = false,
  progress = "",
  pendingQuestion = "",
}: {
  busy: boolean;
  error: string;
  run: Run | null;
  refresh: () => Promise<void>;
  readOnly?: boolean;
  progress?: string;
  pendingQuestion?: string;
}) {
  const fallbackLabel = run && fallbackLabels.get(run.model_id);
  return (
    <section aria-live="polite">
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {busy ? (
        <div className="result-loading">
          {(run?.input_text || pendingQuestion) && <p className="investigation-question">{run?.input_text || pendingQuestion}</p>}
          <p role="status">{progress || (run?.status === "running" ? "Investigation in progress…" : "Starting your investigation…")}</p>
          {fallbackLabel && <p className="metadata">Using {fallbackLabel} fallback</p>}
          {run?.status === "running" && <Elapsed started={run.started_at} />}
          <div className="result-skeleton" aria-busy={true} aria-hidden="true"><span /><span /><span /></div>
        </div>
      ) : run ? (
        <>
          {readOnly && <p className="metadata">Recorded research case · read-only</p>}
          {fallbackLabel && <p className="metadata">Investigated using {fallbackLabel}</p>}
          {run.status === "completed" && <ResultCards run={run} refresh={refresh} readOnly={readOnly} />}
          {run.status === "completed" && !readOnly && <div className="investigation-actions">
            <button onClick={() => {
              const url = new URL("/workspace", window.location.origin);
              url.searchParams.set("run", run.run_id);
              void navigator.clipboard.writeText(url.href);
            }}>Copy investigation link</button>
            <button onClick={() => downloadInvestigation(run)}>Download investigation JSON</button>
          </div>}
          {run.status === "running" && (
            <p role="status">
              Processing continues. Load this saved run again shortly.
            </p>
          )}
          {run.status === "failed" && (
            <p role="alert">
              {run.errors?.includes("provider_rate_limit") ? "The current usage limit has been reached."
                : run.errors?.includes("interrupted_or_expired") ? "Your investigation was interrupted."
                : run.errors?.includes("provider_output_validation") ? "The AI provider returned a response we could not validate. You can try the investigation again."
                  : "The investigation service could not finish this request."}
            </p>
          )}
          <details>
            <summary>Investigation trace</summary>
            <p className="metadata">{run.run_id} · {run.model_id} · {(run.duration_ms / 1000).toFixed(2)} s · {run.usage?.model_calls ?? 0} model requests</p>
            {(run.trace ?? []).map((event, i) => (
              <p className="metadata" key={i}>
                {String(event.node)} · {String(event.operation)} ·{" "}
                {String(event.status)}· claim {Number(event.claim_index) + 1} ·
                retry {String(event.retry_count)}
              </p>
            ))}
          </details>
        </>
      ) : (
        <div className="empty">
          <svg viewBox="0 0 32 32" fill="none" aria-hidden="true"><path d="M8 5h12l5 5v17H8zM12 16h9m-9 5h6m2-16v6h5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/></svg>
          <h2>Evidence starts with a question.</h2>
          <p>
            Submit a question or claim to get an answer with verified source passages.
          </p>
        </div>
      )}
    </section>
  );
}

export function Workspace({
  initialRunId = "", archivedRun, initialRun, initialAvailability, initialError = "", initialProgress = false,
}: {
  initialRunId?: string;
  archivedRun?: unknown;
  initialRun?: unknown;
  initialAvailability?: unknown;
  initialError?: string;
  initialProgress?: boolean;
}) {
  const archive = archivedRun === undefined ? null : parseRun(archivedRun);
  const [run, setRun] = useState<Run | null>(() => initialRun === undefined ? archive : parseLiveRun(initialRun));
  const [text, setText] = useState(() => initialRun === undefined ? "" : (initialRun as Run).input_text);
  const [busy, setBusy] = useState(() => Boolean(initialRunId) && !initialError &&
    (initialRun === undefined || (initialRun as Run).status === "running"));
  const [error, setError] = useState(initialError);
  const [savedId, setSavedId] = useState(initialRunId);
  const [availability, setAvailability] = useState(() => validAvailability(initialAvailability));
  const [localSubmission, setLocalSubmission] = useState(false);
  const [unlocking, setUnlocking] = useState(false);
  const [unlockError, setUnlockError] = useState("");
  const [checkingAvailability, setCheckingAvailability] = useState(false);
  const [refreshingBudgets, setRefreshingBudgets] = useState(false);
  const unlockPanel = useRef<HTMLDetailsElement>(null);
  const claimInput = useRef<HTMLTextAreaElement>(null);
  const lastRequest = useRef({ text: "", id: "" });
  const [progress, setProgress] = useState("");
  const follow = useRef<AbortController | null>(null);

  useEffect(() => {
    const frame = requestAnimationFrame(() => setLocalSubmission(
      ["localhost", "127.0.0.1"].includes(window.location.hostname) ||
      window.location.origin === process.env.NEXT_PUBLIC_WORKSPACE_ORIGIN,
    ));
    return () => {
      cancelAnimationFrame(frame);
      follow.current?.abort();
    };
  }, []);

  useEffect(() => {
    if (!localSubmission || validAvailability(initialAvailability).available) return;
    const controller = new AbortController();
    // The server-rendered page uses a short deadline so a cold backend cannot block the UI.
    const frame = requestAnimationFrame(() => {
      setCheckingAvailability(true);
      void api("investigate", undefined, availabilityTimeout, controller.signal)
        .then(data => {
          if (!controller.signal.aborted) setAvailability(validAvailability(data));
        })
        .catch(() => {})
        .finally(() => {
          if (!controller.signal.aborted) setCheckingAvailability(false);
        });
    });
    return () => {
      cancelAnimationFrame(frame);
      controller.abort();
    };
  }, [initialAvailability, localSubmission]);

  useEffect(() => {
    const id = initialRunId;
    if (!id || initialError || (initialRun && (initialRun as Run).status !== "running")) return;
    const controller = new AbortController();
    const snapshot = initialRun === undefined
      ? api("runs/" + encodeURIComponent(id), undefined, 15000, controller.signal)
      : Promise.resolve(initialRun);
    snapshot.then(async (data) => {
      const loaded = parseLiveRun(data);
      if (controller.signal.aborted) return;
      setRun(loaded);
      await waitForRun(loaded, setRun, {
        milliseconds: 345000, interval: 3000, progress: initialProgress ? setProgress : undefined, signal: controller.signal,
      });
    }).catch(() => {
      if (!controller.signal.aborted) setError("Cannot load that saved investigation.");
    }).finally(() => {
      if (!controller.signal.aborted) {
        setBusy(false);
        void api("investigate", undefined, availabilityTimeout, controller.signal)
          .then(data => {
            if (!controller.signal.aborted) setAvailability(validAvailability(data));
          }).catch(() => {});
      }
    });
    return () => controller.abort();
  }, [initialRunId, initialRun, initialError, initialProgress]);

  async function unlock(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    const accessKey = new FormData(form).get("access-key");
    form.reset();
    setUnlocking(true);
    setUnlockError("");
    try {
      await api("owner/session", {access_key: accessKey}, 10000);
      setAvailability(status => ({...status, authorized: true}));
      void refreshBudgets();
      claimInput.current?.focus();
    } catch {
      setUnlockError("This browser could not be authorized. Check the local owner access key.");
    } finally {
      setUnlocking(false);
    }
  }

  async function observeRun(loaded: Run) {
    follow.current?.abort();
    const controller = new AbortController();
    follow.current = controller;
    setProgress("");
    await waitForRun(loaded, setRun, {
      milliseconds: 345000, interval: 3000, progress: setProgress, signal: controller.signal,
    });
  }

  async function load() {
    const loaded = parseLiveRun(await api("runs/" + encodeURIComponent(savedId)));
    setRun(loaded);
    rememberRun(loaded.run_id);
    if (loaded.status === "running") await observeRun(loaded);
  }

  async function refreshBudgets() {
    setRefreshingBudgets(true);
    try {
      setAvailability(validAvailability(await api("investigate", undefined, availabilityTimeout)));
    } catch {
      setAvailability(status => ({...status, budgets: undefined}));
    } finally {
      setRefreshingBudgets(false);
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    if (!text.trim() || Array.from(text).length > 1500) {
      setError("Enter one question or claim of up to 1,500 characters.");
      return;
    }
    if (!localSubmission) {
      setError("Open the configured verification workspace to send a question.");
      return;
    }
    if (!availability.available) {
      setCheckingAvailability(true);
      try {
        const status = validAvailability(await api("investigate", undefined, availabilityTimeout));
        setAvailability(status);
        setError(status.available ? "The service is ready. Select the send button again to continue."
          : "The live investigation service is still unavailable. Your question has been kept.");
      } catch {
        setError("Could not reach the investigation service. Your question has been kept.");
      } finally {
        setCheckingAvailability(false);
      }
      return;
    }
    if (!availability.authorized) {
      if (unlockPanel.current) {
        unlockPanel.current.open = true;
        unlockPanel.current.querySelector("input")?.focus();
      }
      return;
    }
    setBusy(true);
    setRun(null);
    try {
      if (lastRequest.current.text !== text ||
        (run?.run_id === lastRequest.current.id && run.status === "failed"))
        lastRequest.current = { text, id: crypto.randomUUID() };
      const id = lastRequest.current.id;
      setSavedId(id);
      const data = parseLiveRun(await api("investigate", {text, request_id: id}, admissionTimeout));
      setRun(data);
      setSavedId(data.run_id);
      rememberRun(data.run_id);
      await observeRun(data);
    } catch (error) {
      setError(error instanceof Error ? error.message : "The investigation could not be started.");
    } finally {
      setBusy(false);
      void refreshBudgets();
    }
  }

  return (
    <div className="workspace">
      <section className="input-panel">
        <div className="workspace-panel-heading"><h2>Investigation</h2><span>EU AI Act</span></div>
        {!availability.available && <p role="status" className="mode-line">
          {checkingAvailability ? "Checking whether live investigations are ready…"
            : "The live investigation service is temporarily unavailable. Saved investigations remain accessible when the knowledge base is available."}
        </p>}
        {localSubmission && availability.available && !availability.authorized && (
          <details ref={unlockPanel}>
            <summary>Unlock investigations</summary>
            <form onSubmit={unlock}>
              <label htmlFor="owner-access-key">Owner access key</label>
              <input id="owner-access-key" name="access-key" type="password" required minLength={32} autoComplete="current-password" />
              <button disabled={unlocking}>{unlocking ? "Unlocking…" : "Unlock"}</button>
              {unlockError && <p role="alert">{unlockError}</p>}
            </form>
          </details>
        )}
        <form onSubmit={submit}>
          <label htmlFor="claim">What would you like to verify?</label>
          <div className="composer">
            <textarea ref={claimInput} id="claim" rows={6} value={text} onChange={(e) => setText(e.target.value)}
              placeholder="Ask a question about the EU AI Act…" aria-describedby="limits" readOnly={busy} />
            <div className="composer-tools">
              <p id="limits" className="metadata">{Array.from(text).length}/1,500 characters · One question or claim
                {localSubmission && availability.available && !availability.authorized && <> · Unlock to send</>}
              </p>
              <button className="ring-button" aria-label={busy ? "Investigating…" : "Start investigation"} title="Start investigation"
                disabled={busy || unlocking || checkingAvailability || !text.trim()}>
                <svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M12 19V5m-6 6 6-6 6 6" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round"/></svg>
              </button>
            </div>
          </div>
        </form>
        {availability.authorized && availability.available && availability.budgets?.length ? (
          <section className="provider-budgets" aria-labelledby="provider-budgets-title">
            <div className="workspace-panel-heading">
              <h3 id="provider-budgets-title">Local usage</h3>
              <button type="button" onClick={refreshBudgets} disabled={refreshingBudgets}>
                {refreshingBudgets ? "Refreshing…" : "Refresh"}
              </button>
            </div>
              <ul aria-label="Usage by provider">
                {availability.budgets.map(budget => (
                  <li key={budget.provider}>
                    <strong>{providerLabels[budget.provider]}</strong>
                    <span>{budgetNumber.format(budget.tokens_accounted)} tokens counted</span>
                    <span>{budgetNumber.format(Math.max(0, budget.token_limit - budget.tokens_accounted))} tokens left</span>
                    <span>{budgetNumber.format(Math.max(0, budget.request_limit - budget.requests_accounted))} requests left</span>
                  </li>
                ))}
              </ul>
            <p className="metadata">Rolling 24 hours. Includes reservations for in-progress and unconfirmed runs. Provider limits also apply.</p>
          </section>
        ) : null}
        {run?.status === "failed" && run.input_text === text && (
          <button type="button" onClick={() => {
            lastRequest.current = {text: "", id: ""};
            setRun(null);
            setError("");
            document.getElementById("claim")?.focus();
          }}>Prepare a new attempt</button>
        )}
        <details>
          <summary>Example questions</summary>
          {examples.map((example) => <button type="button" className="example" key={example} disabled={busy} onClick={() => setText(example)}>{example}</button>)}
        </details>
        <details>
          <summary>Knowledge base coverage</summary>
          <p className="metadata">15 articles and five annexes from the original English EU AI Act published on 12 July 2024. This is a frozen subset.</p>
        </details>
        <form className="saved-run-form" onSubmit={async (event) => {
          event.preventDefault();
          setBusy(true);
          setError("");
          try { await load(); } catch { setError("Cannot load that saved investigation."); }
          finally { setBusy(false); }
        }}>
          <label>Saved run ID<input value={savedId} onChange={(e) => setSavedId(e.target.value)} /></label>
          <button disabled={busy || !savedId}>Load saved result</button>
        </form>
      </section>
      <div>
        <ResultArea busy={busy} error={error} run={run} refresh={load} progress={progress}
          pendingQuestion={text} readOnly={Boolean(archive && run?.run_id === archive.run_id)} />
      </div>
    </div>
  );
}

function validAvailability(value: unknown): Availability {
  const status = value as Availability | null;
  const budgets = status?.budgets;
  return {
    available: status?.available === true,
    authorized: status?.authorized === true,
    budgets: Array.isArray(budgets) ? budgets.filter(validBudget) : undefined,
  };
}

function validBudget(budget: ProviderBudget): boolean {
  return Boolean(budget && Object.hasOwn(providerLabels, budget.provider) &&
    [budget.tokens_accounted, budget.token_limit, budget.requests_accounted, budget.request_limit]
      .every(value => Number.isSafeInteger(value) && value >= 0) &&
    budget.token_limit > 0 && budget.request_limit > 0);
}
function parseLiveRun(value: unknown): Run {
  const run = parseRun(value);
  if (run.assessment_mode !== "hosted") throw new Error("This result is unavailable in the live workspace.");
  return run;
}
