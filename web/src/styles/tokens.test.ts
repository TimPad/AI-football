import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { contrast } from '../features/stages/contrast';

const css = readFileSync(resolve(__dirname, 'tokens.css'), 'utf8');
const read = (block: string): Record<string, string> =>
  Object.fromEntries([...block.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
const brand = read(readFileSync(resolve(__dirname, '../vendor/hse/hse-tokens.css'), 'utf8'));
const light = { ...brand, ...read(css.slice(0, css.indexOf('}'))) };
const dark = { ...light, ...read(css.slice(css.indexOf(':root[data-theme="dark"]'))) };

// Разрешаем ссылки с учётом темы и те смеси sRGB, которые используются в tokens.css.
function color(theme: Record<string, string>, name: string): string {
  const value = theme[name].replace(/var\((--[\w-]+)\)/g, (_, key) => color(theme, key));
  if (/^#[\da-f]{6}$/i.test(value)) return value;
  const mix = value.match(/^color-mix\(in srgb, (#\w+) (\d+)%, (#\w+)\)$/);
  if (!mix) throw new Error([name, value].join(' = '));
  const weight = Number(mix[2]) / 100;
  const channels = [1, 3, 5].map((i) => {
    const channel = (hex: string) => Number.parseInt(hex.slice(i, i + 2), 16);
    return Math.round(channel(mix[1]) * weight + channel(mix[3]) * (1 - weight))
      .toString(16)
      .padStart(2, '0');
  });
  return `#${channels.join('')}`;
}
const TEXT = [
  ['--text', '--app-bg'],
  ['--text', '--surface'],
  ['--text', '--surface-2'],
  ['--text', '--hover'],
  ['--text', '--raised'],
  ['--text-muted', '--surface'],
  ['--text-muted', '--app-bg'],
  ['--text-muted', '--wash'],
  ['--text-muted', '--hover'],
  ['--text-muted', '--surface-2'],
  ['--link', '--surface'],
  ['--link', '--surface-2'],
  ['--link', '--app-bg'],
  ['--text-muted', '--hover'],
  ['--accent-ink', '--accent-strong'],
  ['--accent-soft-ink', '--surface-2'],
  ['--accent-ink', '--accent'],
  ['--accent-soft-ink', '--accent-soft'],
  ['--accent-soft-ink', '--surface'],
  ['--warn', '--warn-soft'],
  ['--warn', '--surface'],
  ['--danger', '--danger-soft'],
  ['--danger', '--surface'],
  ['--ok', '--ok-soft'],
  ['--ok', '--surface'],
  ['--live', '--surface'],
  ['--on-danger', '--danger'],
  ['--selected-ink', '--selected-bg'],
  ['--text', '--info-soft'],
];
const UI = [
  ['--line-strong', '--surface'],
  ['--accent-line', '--surface'],
  ['--focus', '--surface'],
  ['--accent-line', '--app-bg'],
];

describe('контраст токенов (WCAG 2.2 AA)', () => {
  it('тёмная тема: границы полей различимы на карточках и панелях', () => {
    for (const bg of ['--surface', '--surface-2']) {
      expect(contrast(color(dark, '--control-border'), color(dark, bg))).toBeGreaterThanOrEqual(3);
    }
  });
  for (const [name, theme] of [
    ['светлая', light],
    ['тёмная', dark],
  ] as const) {
    it(`${name}: текст не ниже 4,5:1`, () => {
      for (const [fg, bg] of TEXT)
        expect(contrast(color(theme, fg), color(theme, bg)), `${fg} на ${bg}`).toBeGreaterThanOrEqual(4.5);
    });
    it(`${name}: линии и значки не ниже 3:1`, () => {
      for (const [fg, bg] of UI)
        expect(contrast(color(theme, fg), color(theme, bg)), `${fg} на ${bg}`).toBeGreaterThanOrEqual(3);
    });
  }
});
