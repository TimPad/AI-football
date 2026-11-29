import { describe, expect, it } from 'vitest';
import { baseGroups, candidatesOf } from './candidates';
import { base, wideRun } from './identityFixtures';
import { MODEL_CONFIDENCE, modelSamples, predict, probabilityOf, type Sample, trainModel } from './matchModel';
import { decodeEmbedding, lookIndex } from './similar';

// Два игрока с одинаковым цветом и разным признаком SigLIP: модель матча должна их различать.
const sample = (hot: number, noise: number) => {
  const x = new Float64Array(10);
  x[hot] = 1;
  x[9] = 0.5; // «цвет» одинаковый
  x[(hot + 3) % 8] += noise;
  return x;
};
const samples: Sample[] = Array.from({ length: 40 }, (_, i) => ({
  x: sample(i % 2 ? 1 : 2, (i % 5) * 0.05),
  y: i % 2 ? 'p1' : 'p2',
  not: [],
}));
// Третий человек, ещё не размеченный: виден одновременно с обоими игроками.
const stranger: Sample[] = Array.from({ length: 20 }, (_, i) => ({
  x: sample(5, (i % 5) * 0.05),
  y: null,
  not: ['p1', 'p2'],
}));

describe('match model', () => {
  it('tells apart players of the same colour and is confident', () => {
    const model = trainModel(samples);
    expect(model?.classes).toEqual(['p1', 'p2']);
    const r = model ? predict(model, sample(1, 0.02), ['p1', 'p2']) : null;
    expect(r?.playerId).toBe('p1');
    expect(r?.p).toBeGreaterThanOrEqual(MODEL_CONFIDENCE);
  });

  it('chooses only among available players and is not sure of the wrong one', () => {
    const model = trainModel(samples);
    const r = model ? predict(model, sample(1, 0.02), ['p2']) : null;
    expect(r?.playerId).toBe('p2');
    expect(r?.p).toBeLessThan(MODEL_CONFIDENCE);
    expect(model ? predict(model, sample(1, 0), []) : 'none').toBeNull();
  });

  it('does not name a person seen together with the players', () => {
    const model = trainModel([...samples, ...stranger]);
    const r = model ? predict(model, sample(5, 0.02), ['p1', 'p2']) : null;
    expect(r?.p).toBeLessThan(MODEL_CONFIDENCE);
    expect(model ? predict(model, sample(2, 0.02), ['p1', 'p2'])?.playerId : null).toBe('p2');
  });

  it('needs at least two players and keeps learning from the previous weights', () => {
    expect(trainModel(samples.filter((s) => s.y === 'p1'))).toBeNull();
    expect(trainModel([...samples.filter((s) => s.y === 'p1'), ...stranger])).toBeNull();
    const first = trainModel(samples);
    const again = trainModel(samples, first);
    expect(again && probabilityOf(again, sample(2, 0.02), 'p2')).toBeGreaterThan(0.9);
  });

  it('takes undecided candidates seen together with a player as not him', () => {
    const index = lookIndex(wideRun);
    const candidates = candidatesOf(wideRun, baseGroups(wideRun));
    const got = modelSamples(index, candidates, 'A', ['p1', 'p2', 'p3'], base);
    // 1 — p1, 4 — p2; открытый 3 виден вместе с 1 (0:00–0:30); 6 без признака, остальные ни с кем не пересекаются.
    expect(got.map((s) => JSON.stringify([s.y, s.not])).sort()).toEqual(
      ['["p1",[]]', '["p2",[]]', '[null,["p1"]]'].sort(),
    );
  });

  it('decodes a package embedding to a unit vector', () => {
    const bytes = Array.from({ length: 768 }, (_, i) => (i === 3 ? 127 : i === 4 ? 129 : 0)); // 129 = −127
    const v = decodeEmbedding(btoa(String.fromCharCode(...bytes)));
    expect(v[3]).toBeCloseTo(Math.SQRT1_2, 6);
    expect(v[4]).toBeCloseTo(-Math.SQRT1_2, 6);
  });
});
