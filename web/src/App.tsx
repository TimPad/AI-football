import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ThemeLayout } from './components/Theme';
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
// Снимок для статического хостинга — только для зрителя: кабинеты в него не собираются.
const STATIC_SITE = import.meta.env.VITE_STATIC_SITE === '1';
const CabinetRoutes = lazy(() =>
  STATIC_SITE ? Promise.resolve(loadFailure()) : import('./CabinetRoutes').catch(loadFailure),
);
const CaptainRoutes = lazy(() =>
  STATIC_SITE
    ? Promise.resolve(loadFailure())
    : import('./features/captain/CaptainRoutes').then((m) => ({ default: m.CaptainRoutes })).catch(loadFailure),
);
export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<ThemeLayout />}>
          <Route element={<PublicShell />}>
            <Route path="/" element={<PublicHome />} />
            <Route path="/watch" element={<PublicHome />} />
            <Route path="/watch/tournaments" element={<PublicTournamentCatalog />} />
            <Route path="/watch/tournaments/:id" element={<PublicTournamentPage />} />
            <Route path="/watch/tournaments/:id/teams/:teamId" element={<PublicTeamPage />} />
            <Route path="/watch/matches/:id" element={<PublicMatchPage />} />
            <Route path="/watch/players/:id" element={<PublicPlayerHistoryPage />} />
          </Route>
          {!STATIC_SITE && (
            <Route
              path="/captain/*"
              element={
                <Suspense fallback={loadingCabinet}>
                  <CaptainRoutes />
                </Suspense>
              }
            />
          )}
          <Route path="/protocols/:publicId" element={<PublicProtocolPage />} />
          <Route
            path="*"
            element={
              STATIC_SITE ? (
                <Navigate to="/" replace />
              ) : (
                <Suspense fallback={loadingCabinet}>
                  <CabinetRoutes />
                </Suspense>
              )
            }
          />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
