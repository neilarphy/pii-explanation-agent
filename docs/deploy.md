# Деплой сервиса на сервер

Сервер без GPU: в Docker Compose три контейнера — PostgreSQL, приложение (API + собранный фронт) и
Caddy. Caddy берет HTTPS-сертификат Let's Encrypt, закрывает весь сайт логином и паролем (basic auth)
и сам подставляет `X-Access-Token` в запросы к API, поэтому людям нужен только логин. Детектор на
сервер не ставим: демо грузится из готовых логов детектора и ответов агента, новые разборы по кнопке
«Объяснить» идут в LLM через bothub.

## Что нужно

- Linux-сервер с Docker и плагином compose, свободные порты 80 и 443.
- Поддомен с A-записью (и AAAA, если есть IPv6) на IP сервера. Без нее Caddy не получит сертификат.
- Ключ bothub.

## Первый запуск

```bash
# 1. код — ветка main
git clone https://github.com/neilarphy/pii-explanation-agent.git && cd pii-explanation-agent

# 2. логи детектора v5 для демо (~80 МБ): в git их нет, копируем с машины, где их считали
#    (с локальной машины, из корня репозитория); ответы агента уже в git: runs/final, runs/v5-dev
ssh user@server mkdir -p pii-explanation-agent/runs/detector-v5
scp runs/detector-v5/{test-v1,scenarios-v1,ambiguous-v1,hidden-v1,pii-bench,redmadrobot}.jsonl \
    user@server:pii-explanation-agent/runs/detector-v5/

# 3. настройки
cp .env.example .env
openssl rand -hex 32        # → ACCESS_TOKEN
openssl rand -hex 16        # → POSTGRES_PASSWORD
docker run --rm caddy:2.11-alpine caddy hash-password --plaintext 'пароль'   # → BASIC_AUTH_HASH='...'
nano .env                   # LLM_API_KEY, DOMAIN и остальное

# 4. проверить конфиг Caddy до запуска
docker compose run --rm --no-deps caddy caddy validate --config /etc/caddy/Caddyfile

# 5. запуск и демо-данные
docker compose up -d --build
docker compose run --rm app uv run --no-sync python -m scripts.load_demo --reset
```

## Проверка

```bash
docker compose ps                                     # три контейнера running, db healthy
docker compose logs caddy | grep -i certificate       # сертификат получен
curl -sI https://$DOMAIN | head -1                    # 401: без пароля не пускает
curl -s -u hivetrace:пароль https://$DOMAIN/api/sessions | head -c 200   # JSON со списком сессий
```

В браузере: окно логина, затем список сессий; открыть сессию, нажать «Объяснить» у находки без
разбора — ответ агента за 10–40 секунд.

## Обновление и остановка

```bash
git pull && docker compose up -d --build     # новая версия; база в томе pgdata сохраняется
docker compose logs -f app                   # логи приложения
docker compose down                          # остановить (тома с базой и сертификатом остаются)
```

Сменить пароль: новый хэш в `.env`, затем `docker compose up -d caddy`.
