# Azure Deployment Without a Domain

Use this mode when you do not have a domain yet. The app is not exposed to the public internet. You access Streamlit through an SSH tunnel.

## 1. Azure VM

- Ubuntu 24.04 LTS x64.
- Start with 8 vCPU / 32 GB RAM.
- Attach a data disk of at least 256 GB and mount it at `/mnt/notebooklm`.
- NSG inbound rules:
  - Allow TCP 22 only from your IP.
  - Do not open 8501, 8080, 5432, 6333, 6334, or 6379.

## 2. VM Setup

Install Docker and clone this repo on the VM.

Create data directories:

```bash
sudo mkdir -p /mnt/notebooklm/{postgres,qdrant,redis,app_data,app_logs,models}
sudo chown -R "$USER":"$USER" /mnt/notebooklm
```

Place the llama.cpp model here:

```text
/mnt/notebooklm/models/gemma-4-26b-a4b-it-UD-Q4_K_M.gguf
```

Create the VM environment file:

```bash
cp infrastructure/docker/.env.azure.example .env
```

Edit `.env` and set:

- `POSTGRES_PASSWORD`
- `GEMINI_API_KEY`

## 3. Run on the VM

```bash
docker compose \
  --env-file .env \
  -f infrastructure/docker/docker-compose.yml \
  -f infrastructure/docker/docker-compose.azure-tunnel.yml \
  up -d --build
```

Check status:

```bash
docker compose \
  --env-file .env \
  -f infrastructure/docker/docker-compose.yml \
  -f infrastructure/docker/docker-compose.azure-tunnel.yml \
  ps
```

## 4. Connect From Your Computer

Run this on your local computer:

```bash
ssh -L 8501:127.0.0.1:8501 azureuser@<AZURE_VM_PUBLIC_IP>
```

Open:

```text
http://localhost:8501
```

## 5. Later, When You Have a Domain

Add a reverse proxy with HTTPS and open only ports 80 and 443. Until then, keep the app private through SSH tunnel.
