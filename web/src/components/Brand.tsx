import { Link } from 'react-router-dom';

export function Brand({ to = '/' }: { to?: string }) {
  return (
    <Link className="app-logo" to={to}>
      <b>AI</b> Football
    </Link>
  );
}
