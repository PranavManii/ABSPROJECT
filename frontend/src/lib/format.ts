export function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

export function formatFixed(
  value: unknown,
  digits = 2,
  fallback = "Unavailable",
): string {
  return isFiniteNumber(value) ? value.toFixed(digits) : fallback;
}

export function formatPercent(
  value: unknown,
  digits = 1,
  fallback = "Unavailable",
): string {
  return isFiniteNumber(value) ? `${(value * 100).toFixed(digits)}%` : fallback;
}

export function safeBarValue(value: unknown, scale = 1): number {
  return isFiniteNumber(value) ? value * scale : 0;
}
