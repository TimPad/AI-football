import { Navigate, Route, Routes } from 'react-router-dom';
import { PlayerHistory } from './features/analysis/PlayerHistory';
import { AuthProvider, Login, Private } from './features/auth/Auth';
import { CatalogPage } from './features/catalog/CatalogPage';
import { RosterPage } from './features/catalog/RosterPage';
import { TeamPage } from './features/catalog/TeamEditor';
import { HallList, HallPage } from './features/halls/HallPage';
import { MatchWorkspacePage } from './features/matches/MatchWorkspace';
import { CabinetShell } from './features/navigation/CabinetShell';
import { RosterImportPage } from './features/roster-import/RosterImportPage';
import { TournamentList } from './features/tournaments/TournamentList';
import { TournamentCreate, TournamentSetup } from './features/tournaments/TournamentSetup';
import { TournamentPage } from './features/tournaments/TournamentWorkspace';
export default function CabinetRoutes() {
  return (
    <AuthProvider>
      <Routes>
        <Route path="/login" element={<Login />} />
        <Route
          element={
            <Private>
              <CabinetShell />
            </Private>
          }
        >
          <Route path="/tournaments" element={<TournamentList />} />
          <Route path="/tournaments/new" element={<TournamentCreate />} />
          <Route path="/tournaments/:id/setup" element={<TournamentSetup />} />
          <Route path="/roster-imports/:id" element={<RosterImportPage />} />
          <Route path="/tournaments/:id" element={<TournamentPage />} />
          <Route path="/teams" element={<CatalogPage key="teams" kind="teams" />} />
          <Route path="/teams/new" element={<TeamPage />} />
          <Route path="/teams/:id" element={<TeamPage />} />
          <Route path="/halls" element={<HallList />} />
          <Route path="/halls/new" element={<HallPage />} />
          <Route path="/halls/:id" element={<HallPage />} />
          <Route path="/players/:id/analysis" element={<PlayerHistory />} />
          <Route path="/players" element={<CatalogPage key="players" kind="players" />} />
          <Route path="/tournaments/:id/teams/:entryId" element={<RosterPage />} />
          <Route path="/matches/:id" element={<MatchWorkspacePage />} />
        </Route>
        <Route path="*" element={<Navigate to="/tournaments" replace />} />
      </Routes>
    </AuthProvider>
  );
}
