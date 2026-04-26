# Azure Production Deployment

This project runs on Azure as a single Ubuntu VM with Docker Compose. The app, Postgres, Qdrant, and Redis stay on the Docker network. Caddy is the only public entry point on ports 80 and 443.

## 1. Azure Resources

- Create an Ubuntu 24.04 LTS x64 VM, starting at 8 vCPU / 32 GB RAM.
- Attach a managed data disk of at least 256 GB and mount it at `/mnt/notebooklm`.
- Configure the Network Security Group:
  - Allow TCP 22 only from your IP.
  - Allow TCP 80 and 443 from the internet.
  - Do not allow 8501, 8080, 5432, 6333, 6334, 6379 from the internet.
- Point your DNS `A` record to the VM public IP.

## 2. VM Setup

Install Docker Engine and the Docker Compose plugin, then clone or copy this repository to the VM.

Create the data directories:

```bash
sudo mkdir -p /mnt/notebooklm/{postgres,qdrant,redis,app_data,app_logs,caddy_data,caddy_config,models}
sudo chown -R "$USER":"$USER" /mnt/notebooklm
```

Copy the llama.cpp model file to:

```bash
/mnt/notebooklm/models/Qwen3-8B-Q4_K_M.gguf
```

Create the production environment file:

```bash
cp infrastructure/docker/.env.azure.example .env
```

Edit `.env` and set:

- `AZURE_APP_DOMAIN`
- `POSTGRES_PASSWORD`
- `GEMINI_API_KEY`

## 3. Run

From the repository root:

```bash
docker compose \
  --env-file .env \
  -f infrastructure/docker/docker-compose.yml \
  -f infrastructure/docker/docker-compose.azure.yml \
  up -d --build
```

Check status:

```bash
docker compose \
  --env-file .env \
  -f infrastructure/docker/docker-compose.yml \
  -f infrastructure/docker/docker-compose.azure.yml \
  ps
```

Open `https://<AZURE_APP_DOMAIN>`.

## 4. Existing Databases

For a fresh database, `config/init.sql` initializes the schema. If you restore an older database, run the additive migrations after Postgres is up:

```bash
docker compose --env-file .env -f infrastructure/docker/docker-compose.yml -f infrastructure/docker/docker-compose.azure.yml exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < migrations/add_agent_assets.sql

docker compose --env-file .env -f infrastructure/docker/docker-compose.yml -f infrastructure/docker/docker-compose.azure.yml exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < migrations/add_agentic_rag_v2.sql
```

## 5. Operations

- Use Azure disk snapshots for regular backups.
- Use `docker stats` to watch CPU and memory.
- If the VM is memory constrained, reduce concurrency in `.env` or resize the VM to 64 GB RAM.
