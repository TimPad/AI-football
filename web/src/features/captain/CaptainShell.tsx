import { LogOut, ScanFace, Users } from 'lucide-react';
import { Link, NavLink, Outlet, useMatch, useNavigate } from 'react-router-dom';
import { api } from '../../api/client';
import type { TeamProfile } from '../../api/domain';
import { useLoad } from '../../components/ui';
import { useCaptainAuth } from './CaptainAuth';
import './captain.css';

export function CaptainShell() {
  const { session, logout } = useCaptainAuth();
  const teamId = useMatch('/captain/teams/:id/*')?.params.id;
  const applications = useMatch('/captain/teams/:id/applications');
  const checking = useMatch('/captain/identity-tasks/*');
  return (
    <div className="captain-shell">
      <a className="skip-main" href="#main-content">
        К содержимому
      </a>
      <header className="captain-top">
        <Link className="app-logo" to="/" aria-label="AI Football · Открыть сайт">
          <b>AI</b> Football
        </Link>
        <nav aria-label="Кабинет капитана">
          <Link to="/captain" aria-current={checking ? undefined : 'page'}>
            <Users aria-hidden="true" />
            Мои команды
          </Link>
          <NavLink to="/captain/identity-tasks">
            <ScanFace aria-hidden="true" />
            Проверка игроков
          </NavLink>
        </nav>
        <span>{session!.display_name}</span>
        <button type="button" className="icon-button" aria-label="Выйти" title="Выйти" onClick={() => void logout()}>
          <LogOut aria-hidden="true" />
        </button>
      </header>
      <main id="main-content" tabIndex={-1}>
        {teamId && teamId !== 'new' && <TeamNavigation id={teamId} applications={!!applications} />}
        <Outlet />
      </main>
    </div>
  );
}

function TeamNavigation({ id, applications = false }: { id: string; applications?: boolean }) {
  const navigate = useNavigate();
  const teams = useLoad(() => api<{ items: TeamProfile[] }>('/captain/teams'), 'team-picker');
  const base = `/captain/teams/${id}`;
  return (
    <div className="captain-team-tools">
      <nav className="section-nav" aria-label="Разделы команды">
        <NavLink to={base} end>
          Состав
        </NavLink>
        <NavLink to={`${base}/applications`}>Турниры и заявки</NavLink>
      </nav>
      {teams.data && teams.data.items.length > 1 && teams.data.items.some((team) => team.id === id) && (
        <select
          aria-label="Моя команда"
          value={id}
          onChange={(e) => navigate(`/captain/teams/${e.target.value}${applications ? '/applications' : ''}`)}
        >
          {teams.data.items.map((team) => (
            <option key={team.id} value={team.id}>
              {team.name}
            </option>
          ))}
        </select>
      )}
    </div>
  );
}
