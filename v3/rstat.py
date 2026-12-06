import math
from scipy.stats import binomtest
def wil(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
def ci(a, b):
    S = sorted(set(a) & set(b)); n = len(S)
    A = sum(a[s]['ok'] and b[s]['ok'] for s in S); b10 = sum(a[s]['ok'] and not b[s]['ok'] for s in S); b01 = sum(b[s]['ok'] and not a[s]['ok'] for s in S); C = n - A - b10 - b01
    pa, pb = (A + b10) / n, (A + b01) / n; l1, u1 = wil(A + b10, n); l2, u2 = wil(A + b01, n)
    den = math.sqrt((A + b10) * (C + b01) * (A + b01) * (C + b10)); phi = 0 if den == 0 else (A * C - b10 * b01) / den
    d = pa - pb
    lo = d - math.sqrt(max(0, (pa - l1) ** 2 - 2 * phi * (pa - l1) * (u2 - pb) + (u2 - pb) ** 2))
    hi = d + math.sqrt(max(0, (u1 - pa) ** 2 - 2 * phi * (u1 - pa) * (pb - l2) + (pb - l2) ** 2))
    p = binomtest(b10, b10 + b01).pvalue if b10 + b01 else 1.0
    return n, b10, b01, 100 * d, 100 * lo, 100 * hi, p
