import { lazy, Suspense } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import { Loading } from './components/ui';
import { PublicShell } from './features/navigation/PublicShell';
import { PublicProtocolPage } from './features/protocol/PublicProtocolPage';
import { PublicMatchPage } from './features/public/PublicMatchPage';
import { PublicHome, PublicTournamentCatalog, PublicTournamentPage } from './features/public/PublicPages';
import { PublicPlayerHistoryPage } from './features/public/PublicPlayerHistoryPage';
import { PublicTeamPage } from './features/public/PublicTeamPage';

// A guest needs neither the video editor nor the private setup workflows.
function UnavailableCabinet() {
  return (
    <main className="login">
      <section className="surface">
        <h1>Кабинет не загрузился</h1>
        <p>Проверьте соединение и повторите попытку.</p>
        <button type="button" className="primary" onClick={() => window.location.reload()}>
          Повторить
        </button>
      </section>
    </main>
  );
}
const loadingCabinet = (
  <main className="login">
    <Loading error={null} />
  </main>
);
const loadFailure = () => ({ default: UnavailableCabinet });
const CabinetRoutes = lazy(() => import('./CabinetRoutes').catch(loadFailure));
const CaptainRoutes = lazy(() =>
  import('./features/captain/CaptainRoutes').then((m) => ({ default: m.CaptainRoutes })).catch(loadFailure),
);
export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<PublicShell />}>
          <Route path="/" element={<PublicHome />} />
          <Route path="/watch" element={<PublicHome />} />
          <Route path="/watch/tournaments" element={<PublicTournamentCatalog />} />
          <Route path="/watch/tournaments/:id" element={<PublicTournamentPage />} />
          <Route path="/watch/tournaments/:id/teams/:teamId" element={<PublicTeamPage />} />
          <Route path="/watch/matches/:id" element={<PublicMatchPage />} />
          <Route path="/watch/players/:id" element={<PublicPlayerHistoryPage />} />
        </Route>
        <Route
          path="/captain/*"
          element={
            <Suspense fallback={loadingCabinet}>
              <CaptainRoutes />
            </Suspense>
          }
        />
        <Route path="/protocols/:publicId" element={<PublicProtocolPage />} />
        <Route
          path="*"
          element={
            <Suspense fallback={loadingCabinet}>
              <CabinetRoutes />
            </Suspense>
          }
        />
      </Routes>
    </BrowserRouter>
  );
}
