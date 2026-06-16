# Secrets & API Keys (deferred)

**Nothing in this repo needs a key to run, train, evaluate, test, or serve.**
Everything below is *optional* — add it when you move beyond the local synthetic
demo. Put keys in a git-ignored `.env` or in **GitHub → Settings → Secrets and
variables → Actions**. Never commit them.

---

## 1. Real datasets (optional)
Replace the synthetic generator with a real series.

| Source | Key / access |
|--------|--------------|
| Kaggle datasets | `KAGGLE_USERNAME`, `KAGGLE_KEY` (from `kaggle.json`) |
| UCI / public CSVs | usually no key — just a URL |

To integrate: load the series into a 1-D NumPy array and point
`forecast.data.dataset.load_series` at it (or save it to `data/series.npy`).
Common choices: UCI Electricity Load, PEMS traffic, energy demand.

## 2. Hosted experiment tracking (optional)
Local **TensorBoard** needs no key. For Weights & Biases:

| Variable | Purpose |
|----------|---------|
| `WANDB_API_KEY` | log runs/metrics to wandb.ai |

Add a `wandb.init()` call in `forecast/train.py` alongside the existing
TensorBoard writer.

## 3. Cloud deployment (optional)
Serve the forecast API on a host. Pick one and add the secret to GitHub Actions
to enable a deploy job.

| Target | Secret(s) |
|--------|-----------|
| Hugging Face Spaces | `HF_TOKEN` |
| Render | `RENDER_API_KEY`, `RENDER_SERVICE_ID` |
| Fly.io | `FLY_API_TOKEN` |
| AWS | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` |

---

### Checklist when you're ready to go beyond local
- [ ] Add the secret(s) to GitHub Actions (and a local `.env` for dev)
- [ ] Confirm `.env` is git-ignored (it is)
- [ ] Wire the secret into the relevant module / workflow
- [ ] Rotate any key that was ever printed or shared
