"""Exact-arithmetic analytical properties of RESCO (paper Sec. IV).
Certificates concern self-inclusion at fixed weights, bank and threshold,
not retraining, adversarial robustness, or final-label stability.
"""
import math
import numpy as np

EPSILON = 1e-12


def pooling_distortion(out, inc, n_out, n_in):
    """Weighted squared role-mean reconstruction distortion, positive supports."""
    out, inc = np.asarray(out, dtype=np.float64), np.asarray(inc, dtype=np.float64)
    no, ni = np.asarray(n_out, dtype=np.float64), np.asarray(n_in, dtype=np.float64)
    if out.shape != inc.shape or out.ndim < 1 or no.shape != out.shape[:-1] or ni.shape != no.shape:
        raise ValueError("Aligned means and supports required")
    if not all(np.isfinite(v).all() for v in (out, inc, no, ni)) or (no <= 0).any() or (ni <= 0).any():
        raise ValueError("Finite means and positive supports required")
    total = no + ni
    return (no/total)*(ni/total)*np.sum((out-inc)**2, axis=-1)


def profile_bound(support, width, clip=(-10., 10.)):
    """Sharp LOEO mean bound under clipping alone; singleton goes to zero."""
    n = np.asarray(support, dtype=np.float64)
    lo, hi = map(float, clip)
    if width < 1 or not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
        raise ValueError("Invalid dimension or clipping interval")
    if not np.isfinite(n).all() or (n < 1).any() or (n != np.floor(n)).any():
        raise ValueError("Positive integer full-profile supports required")
    return np.sqrt(width)*np.where(n == 1, max(abs(lo), abs(hi)), (hi-lo)/n)


def support_embedding_bound(n_out, n_in, width, l_out, l_in, clip=(-10., 10.)):
    if not all(math.isfinite(v) and v >= 0 for v in (l_out, l_in)):
        raise ValueError("Nonnegative finite Lipschitz factors required")
    return l_out*profile_bound(n_out,width,clip)+l_in*profile_bound(n_in,width,clip)


def support_score_bound(full_z, d_support, epsilon=EPSILON):
    """Beta_e; the counterfactual LOEO embedding is not an input."""
    z = np.asarray(full_z, dtype=np.float64)
    d = np.asarray(d_support, dtype=np.float64)
    if z.ndim != 2 or d.shape != (len(z),):
        raise ValueError("Aligned embeddings and bounds required")
    if not math.isfinite(epsilon) or epsilon <= 0 or not np.isfinite(z).all() or not np.isfinite(d).all() or (d < 0).any():
        raise ValueError("Invalid embedding, bound or epsilon")
    return np.minimum(2.,2.*d/(np.linalg.norm(z,axis=1)+epsilon))


def rejection_certificate(full_scores, beta, tau, numerical_margin=0.):
    """Sufficient acceptance/rejection; ties accepted. Margin is diagnostic."""
    r,b = np.asarray(full_scores,dtype=np.float64),np.asarray(beta,dtype=np.float64)
    if r.shape != b.shape or not np.isfinite(r).all() or not np.isfinite(b).all() or (b < 0).any():
        raise ValueError("Finite aligned scores and nonnegative bounds required")
    if not math.isfinite(tau) or not math.isfinite(numerical_margin) or numerical_margin < 0:
        raise ValueError("Invalid threshold or margin")
    accept = r+b+numerical_margin <= tau
    reject = r-b-numerical_margin > tau
    return dict(stable_acceptance=accept,stable_rejection=reject,certified=accept|reject,
                lower=np.maximum(0.,r-b),upper=np.minimum(2.,r+b))


def cache_payload_bytes(n_hosts, embedding_dim, bytes_per_scalar=4, missing_rows=1):
    """Two projected role tables including the reserved missing-host row."""
    if min(n_hosts,missing_rows)<0 or min(embedding_dim,bytes_per_scalar)<1:
        raise ValueError("Invalid cache dimensions")
    return 2*(n_hosts+missing_rows)*embedding_dim*bytes_per_scalar


def cache_break_even(build_seconds, uncached_seconds, cached_seconds):
    """Smallest integer N with build + N*C_c < N*C_u, or None."""
    if not all(math.isfinite(v) and v>=0 for v in (build_seconds,uncached_seconds,cached_seconds)):
        raise ValueError("Finite nonnegative costs required")
    gain = uncached_seconds-cached_seconds
    return math.floor(build_seconds/gain)+1 if gain>0 else None
