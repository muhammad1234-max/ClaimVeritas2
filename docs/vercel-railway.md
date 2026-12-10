# Deploy ClaimVeritas on Vercel and Railway

Use one Vercel Next.js project, one Railway API replica and one persistent Railway PostgreSQL service with pgvector. The hosted workspace is for a single owner. Keep its access key private.

1. In Railway, create a Free project. Add a pgvector PostgreSQL service with a persistent database volume. Keep the database private.
2. Add the GitHub repository as the API service. Keep the build context at the repository root and set `RAILWAY_DOCKERFILE_PATH=/backend/Railway.Dockerfile`. Supply the private database URL as `DATABASE_URL` using the `postgresql+psycopg://` scheme. Set the API health check path to `/api/v1/health`. Generate a public HTTPS domain for the API so Vercel can proxy to it.
3. For the first deployment set `APP_INFERENCE_MODE=mock` and `LIVE_LLM_ENABLED=false` in Railway. The image prepares the pinned assets. Startup runs migrations and ingests the corpus. Check `/api/v1/ready` on Railway before connecting Vercel.
4. In Vercel, import the same branch with framework Next.js, root directory `frontend`, and **Include source files outside of the Root Directory** enabled. Set Production `BACKEND_URL` to the Railway API HTTPS origin. Deploy and check `/showcase`, `/presentation`, `/api/v1/ready`, and `/api/v1/mode`. This uses zero provider quota. The composer shows live investigations unavailable during this check.
5. Copy the exact production Vercel origin, including `https://` and excluding a trailing slash. Set it as `NEXT_PUBLIC_WORKSPACE_ORIGIN` in Vercel and `HOSTED_WORKSPACE_ORIGIN` in Railway. Redeploy Vercel so the browser bundle contains the origin. Use one stable production domain for owner sign-in and saved run cookies.
6. In Railway only, configure `LOCAL_OWNER_KEY` with a new random 32-byte-or-longer secret, plus `GROQ_API_KEY`, `GEMINI_API_KEY`, and `OPENROUTER_API_KEY`. Set `GROQ_FREE_TIER_CONFIRMED=true` and `GEMINI_FREE_TIER_CONFIRMED=true` after verifying both accounts. To enable live verification, set `APP_INFERENCE_MODE=groq` and `LIVE_LLM_ENABLED=true` and redeploy. Unlock through the Vercel workspace using the independent owner key. Read the usage panel and mode endpoint to check readiness without sending a question.

Provider order is Groq, Gemini, then OpenRouter's pinned free Nemotron route. Opening the app, unlocking, reading usage and loading saved results do not dispatch inference. Submitting a question uses quota.

To allow visitors to submit on the configured hosted domain, set `HOSTED_PUBLIC_INVESTIGATIONS=true` on the backend and redeploy. Visitors share the deployment's provider budgets and single worker. Each run still gets its own browser cookie for reading the result. Keep `LOCAL_OWNER_KEY` configured because it signs those cookies. Provider budget details remain available only to the owner.

The API uses Railway's ephemeral filesystem for active progress journals and its single-worker lock. Keep one API replica. A restart can interrupt a running investigation and discard its progress history. Completed investigations and quota records persist in PostgreSQL. Test runtime memory and cold starts before a demo. The Free plan has finite compute credits and no always-on guarantee.

## Seed the corpus from your computer if first startup is slow

Fresh embedding generation can approach the Free service's memory ceiling. On the Railway database service, temporarily enable a TCP proxy and use its external database URL on your computer. Use a fresh database, keep the URL private, and remove the proxy after setup. Replace the URL's scheme with `postgresql+psycopg://` if needed. Leave the Railway API on its private database URL.

```powershell
uv sync --project backend --frozen --extra dev
$env:DATABASE_URL = Read-Host "Railway external SQLAlchemy database URL" -MaskInput
try {
    .\backend\.venv\Scripts\alembic.exe -c backend/alembic.ini upgrade head
    if ($LASTEXITCODE -ne 0) { throw "Migration failed" }
    .\backend\.venv\Scripts\python.exe scripts/corpus_db.py prepare-model
    if ($LASTEXITCODE -ne 0) { throw "Model preparation failed" }
    .\backend\.venv\Scripts\python.exe scripts/corpus_db.py ingest
    if ($LASTEXITCODE -ne 0) { throw "Corpus import failed" }
    .\backend\.venv\Scripts\python.exe scripts/corpus_db.py check
} finally {
    Remove-Item Env:DATABASE_URL
}
```

Restart the Railway API once the check passes. It can verify an existing corpus without generating embeddings again.
