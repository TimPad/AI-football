import { ChevronDown } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import './shell.css';

export function PublicShell() {
  const { pathname } = useLocation();
  const matchSection = pathname === '/' || pathname === '/watch' || pathname.startsWith('/watch/matches/');
  return (
    <div className="public-shell">
      <a className="skip-main" href="#main-content">
        К содержимому
      </a>
      <header className="public-header">
        <div className="public-header-inner">
          <Link className="app-logo" aria-label="AI Football" to="/">
            <b>AI</b> <span>Football</span>
          </Link>
          <nav aria-label="Навигация зрителя">
            <Link
              to="/"
              className={matchSection ? 'active' : undefined}
              aria-current={matchSection ? (pathname === '/' ? 'page' : 'location') : undefined}
            >
              Матчи
            </Link>
            <NavLink to="/watch/tournaments">Турниры</NavLink>
            <SignInMenu />
          </nav>
        </div>
      </header>
      <main className="public-main" id="main-content" tabIndex={-1}>
        <Outlet />
      </main>
      <footer className="public-footer">AI Football · Матчи, расписание и трансляции</footer>
    </div>
  );
}

// One entry for both cabinets: the guest picks a role, not a page with its own login.
function SignInMenu() {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const { pathname } = useLocation();
  useEffect(() => setOpen(false), [pathname]);
  useEffect(() => {
    if (!open) return;
    const outside = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    };
    const onEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
        box.current?.querySelector('button')?.focus();
      }
    };
    document.addEventListener('pointerdown', outside);
    document.addEventListener('keydown', onEscape);
    return () => {
      document.removeEventListener('pointerdown', outside);
      document.removeEventListener('keydown', onEscape);
    };
  }, [open]);
  return (
    <div className="signin" ref={box}>
      <button
        type="button"
        className="signin-button"
        aria-expanded={open}
        aria-controls="signin-menu"
        onClick={() => setOpen((v) => !v)}
      >
        Войти
        <ChevronDown aria-hidden="true" />
      </button>
      {open && (
        <div id="signin-menu" className="signin-menu" role="group" aria-label="Войти как">
          <Link to="/captain">
            <b>Капитан команды</b>
            <small>Состав, заявки и проверка игроков</small>
          </Link>
          <Link to="/tournaments">
            <b>Организатор</b>
            <small>Турниры, протоколы и публикация</small>
          </Link>
        </div>
      )}
    </div>
  );
}
