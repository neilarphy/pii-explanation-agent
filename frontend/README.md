# frontend

Интерфейс разбора срабатываний детектора ПДн: сессии, диалог с находками и «Объяснить», сводка, качество.
React + Vite + TypeScript, без UI-кита: токены цвета и типографики в `src/styles.css`.

    npm install
    npm run dev      # http://localhost:5173, API проксируется на :8100
    npm run build    # dist/ — отдает FastAPI (uvicorn backend.api.app:app)
