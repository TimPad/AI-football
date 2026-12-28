import { GlassLayer } from '../vendor/liquid-glass/glass-layer';
import { GlassLens } from '../vendor/liquid-glass/glass-lens';

export { GlassTabs } from '../vendor/liquid-glass/glass-tabs';

const optics = { rim: 1.6, reflection: 1.3, borderColor: '#ffffff', borderAlpha: 0.18 };

export function DateGlass({ track = false }: { track?: boolean }) {
  return <ControlGlass backdrop=".center-dates" track={track} />;
}

export function ControlGlass({
  backdrop = '.viewer-replay',
  track = false,
  tinted = false,
}: {
  backdrop?: string;
  track?: boolean;
  tinted?: boolean;
}) {
  return (
    <GlassLayer
      surface="liquid"
      material={tinted ? 'tinted' : 'clear'}
      backdrop={backdrop}
      tint={0.12}
      blur={2}
      optics={optics}
      swell={!track}
      pull={false}
    />
  );
}

// Линза следует за выбранным значением. Ссылки и кнопки сохраняют нативное управление.
export function SelectionGlass({
  value,
  backdrop,
  orientation = 'horizontal',
}: {
  value: string;
  backdrop: string;
  orientation?: 'horizontal' | 'vertical';
}) {
  return (
    <>
      <ControlGlass backdrop={backdrop} track />
      <GlassLens value={value} orientation={orientation} surface="hybrid" />
    </>
  );
}
