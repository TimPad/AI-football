import { ChevronDown } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { STATIC_SITE, snapshotInfo } from '../../api/static';
import { Brand } from '../../components/Brand';
import { ThemePicker } from '../../components/Theme';
import './shell.css';
import './hse.css';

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
          <Brand />
          <nav aria-label="Навигация зрителя">
            <Link
              to="/"
              className={matchSection ? 'active' : undefined}
              aria-current={matchSection ? (pathname === '/' ? 'page' : 'location') : undefined}
            >
              Матчи
            </Link>
            <NavLink to="/watch/tournaments">Турниры</NavLink>
            <ThemePicker />
            {!STATIC_SITE && <SignInMenu />}
          </nav>
        </div>
      </header>
      <main className="public-main" id="main-content" tabIndex={-1}>
        <Outlet />
      </main>
      <footer className="public-footer">
        AI Football · Матчи, расписание и трансляции
        {STATIC_SITE && <SnapshotNote />}
      </footer>
    </div>
  );
}

// В снимке данные не обновляются сами: зритель видит, на какой момент они выгружены.
function SnapshotNote() {
  const [at, setAt] = useState<string | null>(null);
  useEffect(() => {
    snapshotInfo()
      .then((s) => setAt(s.generated_at))
      .catch(() => setAt(null));
  }, []);
  if (!at) return null;
  const when = new Date(at).toLocaleString('ru-RU', {
    timeZone: 'Europe/Moscow',
    day: 'numeric',
    month: 'long',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
  return <> · Данные на {when} (МСК)</>;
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
