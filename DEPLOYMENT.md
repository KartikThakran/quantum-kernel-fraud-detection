# Deployment guide

The [interactive benchmark](https://kartikthakran.github.io/quantum-kernel-fraud-detection/) is live on GitHub Pages. It serves aggregate ULB results from the main branch’s docs directory. The page supports cohort and metric comparisons. It does not run inference. The separate FastAPI and Streamlit services work locally and require hosting account sign-in to deploy the synthetic demo.

## Local rehearsal

1. Install from the root requirements and editable package as in the README.
2. Build demo models in a separate location.

```bash
python -m qfraudx.pipelines.run_quantum_benchmark --synthetic --output artifacts/demo/models --database artifacts/demo/demo.db
QFRAUDX_PUBLIC_DEMO=1 QFRAUDX_MODELS_DIR=artifacts/demo/models QFRAUDX_DB_PATH=artifacts/demo/demo.db uvicorn qfraudx.api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

3. Start `streamlit run app/streamlit_app.py` in a second activated shell. Confirm that the overview identifies generated data, the sample buttons work, the API reports prediction logging disabled and prediction history is empty.

## FastAPI on Render

Open the [Render blueprint](https://dashboard.render.com/blueprint/new?repo=https://github.com/KartikThakran/quantum-kernel-fraud-detection) and connect the repository. Review [render.yaml](render.yaml) before applying. The build installs the package and trains a small seeded synthetic run. The server uses one worker and the host-provided port as documented in [Render’s FastAPI guide](https://render.com/docs/deploy-fastapi). The blueprint [pins Python](https://render.com/docs/python-version) to 3.12.16. Check resource availability and any pricing shown before provisioning. A Linux x86-64 wheel-resolution check passed locally. Peak hosted memory and startup time are unverified.

[Free service constraints](https://render.com/docs/free) include idle spin-down and an ephemeral filesystem. SQLite changes can be lost. Treat this service as disposable. Keep QFRAUDX_PUBLIC_DEMO=1, which rejects real data bundles and disables prediction logs. Never upload local artifacts or data. For restricted or durable use, add access controls, rate limiting and persistent storage before accepting traffic. The demo is unsuitable for financial decisions.

Check the deployed HTTPS URL manually. GET /health must return status ok, quantum_available true and prediction_logging false. GET /dataset must report is_synthetic true. The health route deliberately responds with HTTP 200 even for degraded service, so a successful host health check alone is insufficient.

## Streamlit Community Cloud

Connect the published GitHub repository to [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Choose branch main, entry point `app/streamlit_app.py` and Python 3.12 in Advanced settings. The [app-specific requirements](app/requirements.txt) beside the entry point keep training dependencies off the UI server. See [dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

Enter two root-level settings in the deployment secrets editor. Use the actual Render HTTPS origin for QFRAUDX_API_URL and set QFRAUDX_API_TIMEOUT to the string "90" to allow for cold starts. The API URL is displayed in diagnostics. Never embed a credential in it. The default local address only works when the UI and API share a machine.

Verify the public page in a new browser session. Inspect data provenance, compare both cohorts, submit a synthetic example, run both explanation tools and confirm history stays disabled. Record both URLs and the tested commit in PROJECT_STATUS.md only after these checks. If resources are insufficient, stay local or obtain approval for a larger instance.
