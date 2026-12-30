// Sparse changes in source frames. Each record contains the first frame,
// period, home goals, away goals and cumulative elapsed match seconds.
// Never extrapolate between ticks, including during stoppages.
export function reading(events, index) {
	if (!events?.length || !Number.isFinite(index)) return null;
	// Match floor(index) in replay.seek, tolerating the fps round trip.
	let lo = 0,
		hi = events.length;
	const frame = Math.floor(index + 1e-7);
	while (lo < hi) {
		const mid = (lo + hi) >>> 1;
		if (events[mid][0] <= frame) lo = mid + 1;
		else hi = mid;
	}
	return events[lo - 1] ?? null;
}
