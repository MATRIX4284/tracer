# Local → Cloud metrics with `remote_write`

Your LangGraph agent runs **locally**; your metrics backend is in the **cloud**.
Prometheus pulls, so a cloud Prometheus can't reach your laptop's `localhost:9464`
(NAT/firewall, private IP). The fix is to **push outward**: run a tiny local
Prometheus in *agent mode* that scrapes `:9464` locally and `remote_write`s the
samples to the cloud over outbound HTTPS.

```
your agent :9464  ──scraped locally──▶  prometheus --agent  ──remote_write (HTTPS out)──▶  cloud TSDB  ◀── Grafana
   (unchanged)                          (this config)          NAT/firewall friendly       (Grafana Cloud / Mimir / VM)
```

## Steps

1. **Keep your agent running** (exposes `:9464`) — nothing about the app changes.

2. **Put your cloud token in the git-ignored key file** (never inline it):
   ```bash
   printf '%s' 'YOUR_CLOUD_API_TOKEN' > deploy/observability/remote_write/cloud-api-key
   chmod 600 deploy/observability/remote_write/cloud-api-key
   ```

3. **Edit `agent.yml`** — set `url`, `username`, and the `external_labels` for this host.

4. **Run the agent** (reuses the Prometheus binary you already installed):
   ```bash
   prometheus --agent --config.file=deploy/observability/remote_write/agent.yml
   ```
   Agent mode = scrape + remote_write only, no local TSDB, no `:9090` UI.

5. **Point Grafana at the CLOUD backend** (not localhost): add a Prometheus
   datasource whose URL is your cloud query endpoint, with the same credentials,
   then import the dashboard as usual.

## Filling in `url` / `username` per backend

| Backend | `url` | `username` |
|---|---|---|
| **Grafana Cloud** | `https://prometheus-<region>.grafana.net/api/prom/push` | your numeric **instance ID** |
| **Grafana Mimir** (self-hosted) | `https://<mimir-host>/api/v1/push` | tenant / as configured |
| **VictoriaMetrics** | `https://<vm-host>/api/v1/write` | as configured |
| **Prometheus** (self-hosted, as receiver) | `https://<prom-host>/api/v1/write` | as configured |

> A **self-hosted** Prometheus that receives remote_write must be started with
> `--web.enable-remote-write-receiver`. Grafana Cloud / Mimir / VM accept it out
> of the box.

## Verify it's flowing

- Agent logs show `Done replaying WAL` and no `remote_write` errors.
- In your cloud Grafana, run a quick query — it should return your series with the
  `external_labels` you set (e.g. `tracer_llm_requests_total{source="local-laptop"}`).
- Grafana Cloud has a "remote_write" / billing panel that shows active series
  arriving.

## Azure stack: local app → Azure Monitor managed Prometheus

Use [`agent-azure.yml`](agent-azure.yml) instead of `agent.yml`. The target is an
**Azure Monitor workspace** (Azure Monitor managed service for Prometheus); you
visualize with **Azure Managed Grafana**. Auth is **Microsoft Entra ID**, not an
API key.

```
your local app :9464 ─scrape→ prometheus --agent ─remote_write (Entra ID)→ Azure Monitor workspace ←datasource─ Azure Managed Grafana
```

One-time Azure setup (portal or CLI):

1. **Create an Azure Monitor workspace** (this is the Prometheus metrics store).
2. **Create a Data Collection Endpoint (DCE) + Data Collection Rule (DCR)** for
   Prometheus ingestion, associated with the workspace. The DCE gives you the
   ingestion **host**; the DCR gives the **immutable id** — together they form the
   `url` in `agent-azure.yml`.
3. **Register a Microsoft Entra application** (App registration) and create a
   **client secret**. This is the service principal your laptop authenticates as
   (managed identity is not an option off-Azure).
4. **Grant it the `Monitoring Metrics Publisher` role** on the DCR (or workspace),
   so it's allowed to ingest.

Then, locally:

```bash
export AZURE_TENANT_ID=<entra-tenant-id>
export AZURE_CLIENT_ID=<app-registration-client-id>
export AZURE_CLIENT_SECRET=<app-registration-secret>     # stays in env, not in the file

# set url + tenant_id in agent-azure.yml, then:
prometheus --agent --config.file=deploy/observability/remote_write/agent-azure.yml
```

Visualize:

- **Azure Managed Grafana** → add the **Azure Monitor workspace** as a datasource
  (Prometheus type) → import the dashboard JSON as usual.

Verify it's flowing: query `tracer_llm_requests_total{source="local-laptop"}` in
Azure Managed Grafana, or check the workspace's ingestion metrics in the portal.

> **Inside AKS instead?** You usually don't need this agent at all — enable the
> **Azure Monitor managed Prometheus add-on** on the cluster and annotate your
> pods; it scrapes `:9464` and ingests to the workspace for you. This local-agent
> path is specifically for an app running **off** Azure.

## Notes

- **Security:** metrics are aggregate labels (`model`, `agent`, `tool`, `stop_reason`)
  — no prompt/PII content (that's redacted and never leaves as metrics). Still,
  the token is a secret: it lives only in `cloud-api-key` (git-ignored) via
  `password_file`.
- **Prefer Grafana Alloy / OTel Collector?** Same pattern — scrape `localhost:9464`,
  `remote_write` to the cloud URL. This Prometheus-agent config is the smallest
  option since you already have the binary.
- **Short-lived batch jobs** (agent exits between runs) are the one case where a
  **Pushgateway** fits better than remote_write; a long-running service like this
  should use remote_write.
