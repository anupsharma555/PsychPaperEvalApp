# PaperEval local-only mode

Use local mode for CI, smoke checks, Slack, routine benchmarks, and any source that must remain on the machine. The CLI defaults to local. For an explicit launch, use `./run_app.sh --api-only --backend-port 8000 --llm-provider local` when the port is free. Check `/api/status` for `provider=local` and `openai_api_key_configured=false`. A desktop attached to a running backend inherits its provider.

The desktop and managed web launchers use auto mode on a new server. See the [provider settings](README.md#models-and-providers) for the separate project credential, disclosure and spending controls. A local-only caller omits the hosted provider header. The backend rejects a mismatch. A hosted failure requires review before resubmission.

Local inference alone does not make an offline workflow. Use local PDF uploads, local GROBID with metadata consolidation disabled, and cached model assets for offline work. A URL or DOI lookup requires network access.
