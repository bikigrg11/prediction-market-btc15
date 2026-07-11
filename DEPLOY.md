# Deploy the Kalshi trader 24/7 on Fly.io

Runs all four services (sports desk, BTC-15m lab, both dashboards) on a small
always-on US machine for ~$3-4/month. Your laptop can be off.

## One-time setup

1. **Install the Fly CLI and sign up** (free): https://fly.io/docs/hands-on/install-flyctl/
   ```bash
   brew install flyctl      # mac
   fly auth signup          # or: fly auth login
   ```

2. **Launch the app** (from this folder) — answer "No" to deploy-now, "No" to Postgres/Redis:
   ```bash
   fly launch --no-deploy --name kalshi-trader --region iad
   ```
   (`iad` = US East. Any US region works; Kalshi blocks non-US IPs.)

3. **Create the persistent disk** for the learning state:
   ```bash
   fly volumes create trader_data --region iad --size 1
   ```

4. **Set your secrets** (these never enter git or the image):
   ```bash
   fly secrets set KALSHI_API_KEY_ID="<your-kalshi-api-key-id>"
   fly secrets set KALSHI_PRIVATE_KEY_B64="$(base64 -i secrets/kalshi_private_key.pem)"
   # start in PAPER on the server first; flip to live only when you trust it:
   fly secrets set LIVE_TRADING="false"
   ```

5. **Deploy:**
   ```bash
   fly deploy
   ```

## Check it from anywhere

```bash
fly open                 # opens the BTC-15m dashboard in your browser
fly logs                 # live logs
fly status               # machine health
```
The dashboards are at `https://kalshi-trader.fly.dev` (BTC-15m) — bookmark on
your phone. (Add a password before sharing; see "Securing" below.)

## Going live on the server

Once the paper run looks right:
```bash
fly secrets set LIVE_TRADING="true"   # triggers a restart in --live mode
```
To stop trading instantly:
```bash
fly secrets set LIVE_TRADING="false"  # back to paper
# or fully stop the machine:
fly scale count 0
```

## Notes
- The learning state (brain.json, model, ledgers) lives on the `trader_data`
  volume — it persists across deploys, so the bot keeps everything it learned.
- `auto_stop_machines = false` is deliberate: a trading bot must never sleep.
- Bring the same secrets here that work locally (verify first with
  `python -m src.main balance`).

## Securing the dashboard (recommended before sharing the URL)
The dashboards currently have no auth. Options: put Fly's built-in
`fly proxy` for private access, or add HTTP basic-auth (ask and I'll add a
one-line password gate to the UI servers).
