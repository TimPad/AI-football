import { BookOpen, ChevronDown, ExternalLink, LogOut, MapPin, Menu, Trophy, UserRound, Users, X } from 'lucide-react';
import { type ReactNode, useEffect, useRef, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import { Brand } from '../../components/Brand';
import { ThemePicker } from '../../components/Theme';
import { useAuth } from '../auth/Auth';
import { RailContext } from './rail';
import './shell.css';

// Вверху — «Турниры» и меню «Справочники»; боковое меню есть только внутри турнира (его разделы).
// Так «Команды» турнира и справочник команд не стоят рядом с одинаковыми названиями.
// Ниже 1024px всё уходит в выдвижную панель: сначала разделы турнира, затем справочники.
const CATALOG = [
  { to: '/teams', label: 'Команды', icon: <Users /> },
  { to: '/players', label: 'Игроки', icon: <UserRound /> },
  { to: '/halls', label: 'Залы', icon: <MapPin /> },
];

function CatalogMenu() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => setOpen(false), [location.pathname]);
  useEffect(() => {
    if (!open) return;
    const outside = (e: MouseEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false);
    };
    const onEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setOpen(false);
        box.current?.querySelector('button')?.focus();
      }
    };
    document.addEventListener('mousedown', outside);
    document.addEventListener('keydown', onEscape);
    return () => {
      document.removeEventListener('mousedown', outside);
      document.removeEventListener('keydown', onEscape);
    };
  }, [open]);
  const here = CATALOG.some((c) => location.pathname.startsWith(c.to));
  return (
    <div className="catalog-menu" ref={box}>
      <button
        type="button"
        className={`catalog-toggle${here ? ' active' : ''}`}
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <BookOpen />
        Справочники
        <ChevronDown />
      </button>
      {open && (
        <div className="catalog-list">
          {CATALOG.map((c) => (
            <NavLink key={c.to} to={c.to}>
              {c.icon}
              {c.label}
            </NavLink>
          ))}
        </div>
      )}
    </div>
  );
}

export function CabinetShell() {
  const auth = useAuth();
  const location = useLocation();
  const [open, setOpen] = useState(false);
  const [rail, setRail] = useState<ReactNode>(null);
  const menu = useRef<HTMLButtonElement>(null);
  const drawer = useRef<HTMLElement>(null);
  useEffect(() => setOpen(false), [location.key]);
  useEffect(() => {
    if (!open) return;
    const active = drawer.current?.querySelector<HTMLElement>('[aria-current="page"]');
    (active ?? drawer.current?.querySelector('a'))?.focus();
    const onEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
        menu.current?.focus();
      }
    };
    const wide = window.matchMedia('(min-width: 1024px)');
    const closeOnResize = () => {
      if (wide.matches) setOpen(false);
    };
    wide.addEventListener('change', closeOnResize);
    document.addEventListener('keydown', onEscape);
    return () => {
      wide.removeEventListener('change', closeOnResize);
      document.removeEventListener('keydown', onEscape);
    };
  }, [open]);
  return (
    <div className={`cabinet${rail ? '' : ' no-rail'}`}>
      <a hidden={open} className="skip-main" href="#main-content">
        К содержимому
      </a>
      <header className="cabinet-top">
        <button
          type="button"
          ref={menu}
          aria-controls="cabinet-drawer"
          className="icon-button cabinet-menu"
          onClick={() => setOpen(!open)}
          aria-label="Меню"
          aria-expanded={open}
        >
          {open ? <X /> : <Menu />}
        </button>
        <Brand to="/tournaments" />
        <nav className="cabinet-global" aria-label="Кабинет">
          <NavLink to="/tournaments" end>
            <Trophy />
            Турниры
          </NavLink>
          <CatalogMenu />
        </nav>
        <div className="cabinet-top-right">
          <NavLink to="/" className="top-link">
            <ExternalLink />
            Открыть сайт
          </NavLink>
          <ThemePicker />
          <span className="cabinet-user">
            <UserRound />
            <span>
              <b>{auth.session?.login}</b>
              <small>{auth.session?.can_manage_analytics ? 'Админ+' : 'Администратор'}</small>
            </span>
          </span>
          <button type="button" className="icon-button" onClick={() => void auth.logout()} aria-label="Выйти">
            <LogOut />
          </button>
        </div>
      </header>
      {open && <div className="cabinet-shade" onClick={() => setOpen(false)} />}
      <nav
        ref={drawer}
        id="cabinet-drawer"
        className={`cabinet-rail${open ? ' open' : ''}`}
        aria-label={rail ? 'Турнир' : 'Меню'}
      >
        {rail}
        <div className="rail-global">
          <NavLink to="/tournaments" end>
            <Trophy />
            Все турниры
          </NavLink>
          <h4>Справочники</h4>
          {CATALOG.map((c) => (
            <NavLink key={c.to} to={c.to}>
              {c.icon}
              {c.label}
            </NavLink>
          ))}
        </div>
      </nav>
      <main inert={open} className="cabinet-main" id="main-content" tabIndex={-1}>
        <RailContext.Provider value={setRail}>
          <Outlet />
        </RailContext.Provider>
      </main>
    </div>
  );
}
