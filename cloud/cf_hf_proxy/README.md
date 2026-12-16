# REACH Cloudflare Hugging Face Zero-Leak Proxy

Allows an external AI agent (or cloud GPU runner) to download gated Hugging Face
weights (`facebook/sam-3d-body-dinov3`) using only a revocable `WORKER_AUTH_KEY`:

- Your `HF_TOKEN` stays encrypted inside Cloudflare Worker Secrets (`wrangler secret put HF_TOKEN`).
- Large weights (`model.ckpt` 2.11 GB, `assets/mhr_model.pt` 696 MB) return Hugging Face's
  `302` presigned CDN link (`us.aws.cdn.hf.co`), so bytes transfer directly from AWS/HF CDN to
  the requester without crossing your PC or hitting Cloudflare Worker bandwidth.
- Strictly fail-closed: rejects everything except `GET`/`HEAD` requests matching `ALLOWED_REPOS`.

## Owner Setup (One Time)

```bash
cd cloud/cf_hf_proxy

# 1. Authenticate Wrangler with your Cloudflare account if needed
wrangler login

# 2. Store your Hugging Face token & a fresh random worker key encrypted in Cloudflare
wrangler secret put HF_TOKEN
wrangler secret put WORKER_AUTH_KEY

# 3. Deploy (runs 24/7 on Cloudflare edge free tier even when your PC is off)
wrangler deploy
```

Rotate or revoke anytime without changing your Hugging Face account:

```bash
wrangler secret put WORKER_AUTH_KEY
# or delete the worker completely:
wrangler delete
```

## Agent / Runner Usage

Use either `HF_SAM_ENDPOINT` (proxies ONLY `facebook/sam-3d-body-dinov3` in `cloud/bootstrap_flowhmr.sh`) or standard `HF_ENDPOINT` / `HF_TOKEN`:

```bash
export HF_SAM_ENDPOINT="https://reach-hf-proxy.<your-subdomain>.workers.dev"
export HF_SAM_TOKEN="<WORKER_AUTH_KEY>"
bash cloud/bootstrap_flowhmr.sh
```
