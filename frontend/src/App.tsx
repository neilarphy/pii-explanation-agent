import { ChartBar, ListMagnifyingGlass, Moon, SidebarSimple, Sun, TreeStructure } from "@phosphor-icons/react";
import { createContext, Fragment, type FormEvent, useContext, useEffect, useState } from "react";
import { Link, NavLink, Route, Routes } from "react-router-dom";
import { api, AUTH_EVENT, setToken } from "./api";
import { QualityPage } from "./pages/Quality";
import { SessionPage } from "./pages/Session";
import { SessionsPage } from "./pages/Sessions";
import { SummaryPage } from "./pages/Summary";

type Theme = "light" | "dark";
export interface Crumb {
  label: string;
  to?: string;
  mono?: boolean;
}

const CrumbsContext = createContext<(c: Crumb[]) => void>(() => {});

/** Страница сообщает свои хлебные крошки; первая — всегда раздел консоли. */
export function useCrumbs(crumbs: Crumb[]) {
  const set = useContext(CrumbsContext);
  const key = JSON.stringify(crumbs);
  useEffect(() => set(crumbs), [key]); // eslint-disable-line react-hooks/exhaustive-deps
}

function stored(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function store(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* без хранилища настройка просто не запомнится */
  }
}

function initialTheme(): Theme {
  const saved = stored("theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

/** Сервер требует токен доступа (ACCESS_TOKEN): спрашиваем один раз, храним в браузере. */
function TokenDialog() {
  const [value, setValue] = useState("");
  const submit = (e: FormEvent) => {
    e.preventDefault();
    if (!value.trim()) return;
    setToken(value.trim());
    window.location.reload();
  };
  return (
    <div className="overlay" role="dialog" aria-modal="true" aria-labelledby="token-title">
      <form className="card token-card" onSubmit={submit}>
        <div className="card-head">
          <h2 id="token-title">Вход в консоль</h2>
        </div>
        <p className="muted">Сервис закрыт токеном доступа. Его выдает администратор стенда.</p>
        <label className="field">
          <span>Токен</span>
          <input
            type="password"
            autoFocus
            autoComplete="current-password"
            value={value}
            onChange={(e) => setValue(e.target.value)}
          />
        </label>
        <button className="btn btn-primary" type="submit" disabled={!value.trim()}>
          Войти
        </button>
      </form>
    </div>
  );
}

export function App() {
  const [theme, setTheme] = useState<Theme>(initialTheme);
  const [collapsed, setCollapsed] = useState(stored("sidebar") === "collapsed");
  const [crumbs, setCrumbs] = useState<Crumb[]>([]);
  const [usage, setUsage] = useState<{ live_today: number; daily_limit: number } | null>(null);
  const [needToken, setNeedToken] = useState(false);

  useEffect(() => {
    const ask = () => setNeedToken(true);
    window.addEventListener(AUTH_EVENT, ask);
    return () => window.removeEventListener(AUTH_EVENT, ask);
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    store("theme", theme);
  }, [theme]);

  useEffect(() => store("sidebar", collapsed ? "collapsed" : "open"), [collapsed]);

  const refreshUsage = () => {
    api.health().then(setUsage).catch(() => setUsage(null));
  };
  useEffect(refreshUsage, []);

  return (
    <CrumbsContext.Provider value={setCrumbs}>
      <div className="shell" data-collapsed={collapsed}>
        <aside className="sidebar" aria-label="Навигация">
          <Link to="/" className="logo">
            <span className="logo-blob" aria-hidden />
            HiveTrace
          </Link>
          <div className="side-group">Разбор срабатываний ПДн</div>
          <nav className="side-nav">
            <NavLink to="/" end>
              <ListMagnifyingGlass size={18} /> Сессии
            </NavLink>
            <NavLink to="/summary">
              <TreeStructure size={18} /> Сводка для детектора
            </NavLink>
            <NavLink to="/quality">
              <ChartBar size={18} /> Качество агента
            </NavLink>
          </nav>
          {usage && (
            <div className="side-foot" title="Живых разборов LLM за последние сутки">
              <span>
                Разборов агента за сутки: {usage.live_today} из {usage.daily_limit}
              </span>
              <span className="usage-bar">
                <i style={{ width: `${Math.min(100, (usage.live_today / usage.daily_limit) * 100)}%` }} />
              </span>
            </div>
          )}
        </aside>

        <div className="main">
          <header className="topbar">
            <button
              className="icon-btn"
              onClick={() => setCollapsed(!collapsed)}
              aria-label={collapsed ? "Показать меню" : "Скрыть меню"}
            >
              <SidebarSimple size={18} />
            </button>
            <nav className="crumbs" aria-label="Путь">
              <span>Главная</span>
              {crumbs.map((c, i) => (
                <Fragment key={i}>
                  <span aria-hidden>›</span>
                  {i === crumbs.length - 1 ? (
                    <span className={`here${c.mono ? " mono" : ""}`}>{c.label}</span>
                  ) : c.to ? (
                    <Link to={c.to} className={`mid${c.mono ? " mono" : ""}`}>
                      {c.label}
                    </Link>
                  ) : (
                    <span className="mid">{c.label}</span>
                  )}
                </Fragment>
              ))}
            </nav>
            <div className="topbar-end">
              <button
                className="icon-btn"
                onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
                aria-label={theme === "dark" ? "Светлая тема" : "Темная тема"}
              >
                {theme === "dark" ? <Sun size={18} /> : <Moon size={18} />}
              </button>
            </div>
          </header>

          <Routes>
            <Route path="/" element={<SessionsPage />} />
            <Route path="/sessions/:id" element={<SessionPage onExplained={refreshUsage} />} />
            <Route path="/summary" element={<SummaryPage />} />
            <Route path="/quality" element={<QualityPage />} />
            <Route
              path="*"
              element={
                <main className="page">
                  <div className="card empty">
                    Такой страницы нет. <Link to="/">К списку сессий</Link>
                  </div>
                </main>
              }
            />
          </Routes>
        </div>
      </div>
      {needToken && <TokenDialog />}
    </CrumbsContext.Provider>
  );
}
