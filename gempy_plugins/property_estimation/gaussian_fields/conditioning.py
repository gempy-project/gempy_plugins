"""Component-wise Gaussian conditioning of the actual finite spectral model."""
import numbers
import warnings
from dataclasses import asdict, dataclass

import numpy as np

from ..geological_coordinates._utils import fingerprint, positive_integer
from .results import ConditionalGaussianRealizations, GaussianMoments


class FiniteBasisWarning(UserWarning):
    """The observations of a component pin down a large share of the finite spectral basis,
    so conditional variances (and intervals built on them) are likely too small."""


@dataclass
class _ConditioningBlock:
    indices: np.ndarray
    basis: object
    whitener: object
    projected_basis: object
    mean_coefficients: object
    noise_std: object
    # Unknown-mean (per-component constant feature) terms; None under simple kriging.
    # ``whitened_ones = W^T 1`` so that ``u = W W^T 1 = C_oo^+ 1`` and ``S = |W^T 1|^2``;
    # ``kappa = 1 / (1 / unknown_mean_variance + S)``; ``mean_offset = u . (y - m)``.
    whitened_ones: object = None
    kappa: float = None
    mean_offset: float = None


class ConditionalGaussianField:
    """Reusable Gaussian posterior with a known (simple kriging) or unknown constant mean.

    Uses a Matheron update in coefficient space, independently per geological
    component. Solves use float64 and an eigenvalue-truncated pseudoinverse, with
    no hidden jitter. Inconsistent exact constraints are rejected, including
    conflicting duplicates and observations outside the finite basis's range.
    Storage depends on observations and features, not grid nodes times observations.
    The source simulator and embedding must remain immutable.

    **Kriging view.** The posterior mean is a linear estimator ``m + lambda(x) . (y - m)``.
    ``weights``, ``block_moments``, ``kriging_efficiency``, ``slope_of_regression`` and
    ``diagnostics_for`` expose its weights and support-dependent diagnostics on
    active-node indices (point support) or groups of them (block support; a group
    may straddle components, which are independent a priori and a posteriori).
    Weights for observations in another component are exactly 0.

    **Unknown mean** (``unknown_mean_variance=v``, keyword-only, no default value).
    Each geological component gets one extra constant feature with prior variance
    ``v`` (squared property units) around ``mean``, independent of the stationary
    field and of the other components. With ``C = C_oo + N`` (stationary covariance
    plus noise, pseudo-inverted as above), ``u = C^+ 1``, ``S = 1 . u`` and
    ``kappa = 1 / (1/v + S)``, the exact Sherman-Morrison update of simple kriging is

    - weights ``lambda = lambda_SK + kappa (1 - s) u`` with ``s = sum(lambda_SK)``;
    - variance ``var_SK + kappa (1 - s)**2`` (it includes the mean uncertainty);
    - ``1 - sum(lambda) = (1 - s) / (1 + v S)`` exactly.

    As ``v`` grows this converges to ordinary kriging (one Lagrange constraint per
    component) on the same finite covariance; the deviation of the weight sum from 1
    is the expression above, so it shrinks like ``1 / v`` and depends on the data
    only through ``s`` and ``S`` (recorded per component as ``mean_information``).
    The update is applied to the simple-kriging solution, never to an augmented
    eigendecomposition, so a large ``v`` does not degrade the rank truncation. When
    ``C_oo`` is rank-deficient the constraint acts within its retained range. A
    component without observations keeps zero weights, mean ``mean`` and variance
    ``prior + v``; its draws carry a constant offset with variance ``v``. Draws use a
    separate random stream for the constant (tag 3), so the stationary coefficients
    stay seed-matched with the prior.

    **Finite-feature accuracy.** Conditioning is exact for the simulator's finite
    ``n_features = 2F`` covariance (``simulator.finite_covariance``), which only
    approximates the target ``GaussianCovariance`` with a Monte Carlo error that shrinks
    as ``F`` grows; the empirical table below shows how fast, with no rate implied
    beyond it. In the reference test (6 by 5 node plane, length scale
    2, variance 3 so prior sd 1.73, five exact observations 2.5 to 6.7 apart with
    values spanning 3.5, five basis seeds) the mean absolute error over the nodes
    against exact kriging with the target covariance was, for the posterior mean
    (property units) / the posterior variance (relative to the prior variance):

    ======  =====================  ===========================================
    2F      simple kriging         unknown mean (v=1e8) vs exact ordinary
    ======  =====================  ===========================================
    32      0.43 / 0.089           0.43 / 0.094
    128     0.13 / 0.040           0.13 / 0.044
    512     0.061 / 0.014          0.061 / 0.015
    2048    0.038 / 0.0065         0.039 / 0.0071
    ======  =====================  ===========================================

    With 2F=8192 the maximum error against GSTools ``Simple`` kriging (``gs.Gaussian``
    with ``len_scale = length_scale * sqrt(pi / 2)``, which equals the target exactly)
    was 0.04 to 0.08 in the mean and 0.021 to 0.026 of the prior variance over three
    basis seeds. These are Monte Carlo basis errors, not solver errors; choose
    ``n_frequencies`` accordingly. See ``test_finite_feature_error_against_target_covariance``
    and ``test_dense_basis_matches_gstools_simple_kriging``.

    **Basis load.** Every observation pins down part of the ``2F`` basis, and with exact
    or low-noise data the conditional variance is then underestimated: in a synthetic
    study with about 250 exact observations, 90 % intervals covered 0.74 to 0.90 over
    three seeds with ``n_frequencies = 1024``, 0.87 to 0.96 with 16 times more, and
    far less than nominal with every cell sampled. Each component's diagnostics record ``observations_per_frequency``
    (``n / F``), ``effective_observations`` (``trace(Phi^T (C_oo + N)^+ Phi)``, which
    equals the retained rank for exact data and shrinks as noise grows) and
    ``effective_observations_per_frequency``. A ``FiniteBasisWarning`` (a
    ``UserWarning``) is issued when the last exceeds ``basis_warning_ratio``, so a high
    observation count with small noise warns, while noisy data load the basis less. The
    remedy is a larger ``n_frequencies`` (or a noise variance that reflects the data).

    ``basis_warning_ratio`` (default 0.2, ``None`` disables the warning) is a
    numerical-health knob like ``rank_tolerance``, not a resource threshold: it only
    decides whether the warning is issued and never changes a result. It is a rule of
    thumb: in that study 0.2 fired on the every-cell-sampled replicate checked and on
    2 of the 3 exact-data runs above (ratios 0.19 to 0.22), and stayed silent for the same
    design with noise about 3 % of the sill (ratios 0.12 to 0.19), whose intervals
    still lost about 0.04 of coverage to the finite basis. Lower it for a stricter check.
    """

    def __init__(self, simulator, observations, values, *, mean=0., noise_variance=0., rank_tolerance=1e-12,
                 unknown_mean_variance=None, basis_warning_ratio=0.2):
        self.simulator = simulator
        self.embedding = simulator.embedding
        self.torch = torch = simulator.torch
        if not np.isscalar(mean) or not np.isfinite(mean):
            raise ValueError("mean must be a finite scalar")
        if not np.isfinite(rank_tolerance) or not 0 < rank_tolerance < 1:
            raise ValueError("rank_tolerance must lie strictly between zero and one")
        if unknown_mean_variance is not None:
            if (isinstance(unknown_mean_variance, (bool, np.bool_)) or not np.isscalar(unknown_mean_variance)
                    or not np.isfinite(unknown_mean_variance) or unknown_mean_variance <= 0):
                raise ValueError("unknown_mean_variance must be None or a finite positive scalar "
                                 "(prior variance of the per-component constant, in squared property units)")
            unknown_mean_variance = float(unknown_mean_variance)
        self.unknown_mean_variance = unknown_mean_variance
        if basis_warning_ratio is not None and (isinstance(basis_warning_ratio, (bool, np.bool_))
                                                or not isinstance(basis_warning_ratio, numbers.Real)
                                                or not np.isfinite(basis_warning_ratio) or basis_warning_ratio <= 0):
            raise ValueError("basis_warning_ratio must be None or a finite positive scalar")
        self.mean = float(mean)
        basis, coordinates, components = simulator._observation_basis(observations)
        values = np.asarray(values, dtype=float)
        if values.shape != (len(coordinates),) or not np.isfinite(values).all():
            raise ValueError("values must contain one finite value per observation")
        noise = np.asarray(noise_variance, dtype=float)
        if noise.ndim == 0:
            noise = np.full(len(values), float(noise))
        if noise.shape != values.shape or not np.isfinite(noise).all() or np.any(noise < 0):
            raise ValueError("noise_variance must be finite, nonnegative, and scalar or one per observation")
        self.observation_values = values.copy()
        self.noise_variance = noise.copy()
        self._centered = torch.as_tensor(values - self.mean, dtype=torch.float64, device=simulator.device)
        self._blocks = {}
        self.diagnostics = []
        with torch.no_grad():
            for component in np.unique(components):
                indices = np.flatnonzero(components == component)
                index = torch.as_tensor(indices, device=simulator.device)
                phi = basis[index].to(torch.float64)
                noise_block = torch.as_tensor(noise[indices], dtype=torch.float64, device=simulator.device)
                covariance = phi @ phi.T + torch.diag(noise_block)
                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                relative = max(float(rank_tolerance), len(indices) * torch.finfo(torch.float64).eps)
                retained = eigenvalues > eigenvalues[-1] * relative
                vectors, eigenvalues = eigenvectors[:, retained], eigenvalues[retained]
                centered = self._centered[index]
                unsupported = centered - vectors @ (vectors.T @ centered)
                tolerance = 1e-8 * max(np.sqrt(simulator.covariance.variance), float(torch.linalg.vector_norm(centered)))
                if float(torch.linalg.vector_norm(unsupported)) > tolerance:
                    raise ValueError("Observations are inconsistent with the retained finite-feature covariance rank; "
                                     "check conflicting exact values, increase frequencies, or revise noise/rank_tolerance")
                whitener = vectors / torch.sqrt(eigenvalues)
                projected = whitener.T @ phi
                mean_coefficients = projected.T @ (whitener.T @ centered)
                block = _ConditioningBlock(indices, phi, whitener, projected, mean_coefficients, torch.sqrt(noise_block))
                effective = float((projected ** 2).sum())
                summary = dict(component=int(component), observations=len(indices),
                               exact_observations=int(np.sum(noise[indices] == 0)),
                               observations_per_frequency=len(indices) / simulator.n_frequencies,
                               effective_observations=effective,
                               effective_observations_per_frequency=effective / simulator.n_frequencies,
                               retained_rank=int(retained.sum()),
                               retained_condition_number=float(eigenvalues[-1] / eigenvalues[0]) if len(eigenvalues) else None)
                if unknown_mean_variance is not None:
                    whitened_ones = whitener.T @ torch.ones(len(indices), dtype=torch.float64, device=simulator.device)
                    information = float(whitened_ones @ whitened_ones)
                    block.whitened_ones = whitened_ones
                    block.kappa = 1. / (1. / unknown_mean_variance + information)
                    block.mean_offset = float(whitened_ones @ (whitener.T @ centered))
                    summary['mean_information'] = information
                self._blocks[int(component)] = block
                self.diagnostics.append(summary)
        loaded = [d for d in self.diagnostics if basis_warning_ratio is not None
                  and d['effective_observations_per_frequency'] > basis_warning_ratio]
        if loaded:
            worst = max(loaded, key=lambda d: d['effective_observations_per_frequency'])
            warnings.warn(FiniteBasisWarning(
                "Conditioning data pin down a large share of the finite spectral basis; conditional variances "
                "are likely too small (increase n_frequencies).\n"
                f"{len(loaded)} of {len(self.diagnostics)} component(s) exceed basis_warning_ratio="
                f"{basis_warning_ratio}; worst: component {worst['component']} with {worst['observations']} "
                f"observations, effective {worst['effective_observations']:.1f} for n_frequencies="
                f"{simulator.n_frequencies} (ratio {worst['effective_observations_per_frequency']:.2f})."),
                stacklevel=3)
        fingerprint_metadata = dict(basis=simulator.basis_fingerprint, mean=self.mean, rank_tolerance=rank_tolerance)
        if unknown_mean_variance is not None:
            fingerprint_metadata['unknown_mean_variance'] = unknown_mean_variance
        self._metadata = dict(method='finite_feature_gaussian_conditioning', mean=self.mean,
                              covariance=asdict(simulator.covariance), basis_fingerprint=simulator.basis_fingerprint,
                              observations=len(values), components=self.diagnostics,
                              conditioning_fingerprint=fingerprint(fingerprint_metadata,
                                                                   coordinates, components, values, noise),
                              unknown_mean_variance=unknown_mean_variance, n_features=self.n_features,
                              basis_warning_ratio=basis_warning_ratio,
                              estimation_method=self.estimation_method)

    # ------------------------------------------------------------------
    # kriging view: weights, block moments and C6 diagnostics
    # ------------------------------------------------------------------

    @property
    def n_features(self):
        """Size ``2F`` of the stationary finite-feature basis (the constant feature excluded)."""
        return 2 * self.simulator.n_frequencies

    @property
    def estimation_method(self):
        """C6 ``estimation_method``: which estimator the weights and diagnostics describe."""
        if self.unknown_mean_variance is None:
            return 'finite_feature_simple_kriging'
        return 'finite_feature_unknown_mean_kriging'

    def _row_terms(self, component, phi, *, with_weights=False):
        """Per-row kriging terms for float64 feature rows ``phi`` (points or block averages) of one component.

        ``q`` are the weights in whitened coordinates: ``lambda = q @ W^T``. The
        stationary covariance terms follow C6: ``lambda . c_oB = q . p`` and
        ``lambda^T (C_oo + N) lambda = |q|^2`` because ``W^T (C_oo + N) W = I``.
        """
        torch = self.torch
        prior = (phi ** 2).sum(dim=1)
        block = self._blocks.get(int(component))
        terms = dict(prior=prior)
        if block is None:
            zeros = torch.zeros_like(prior)
            extra = 0. if self.unknown_mean_variance is None else self.unknown_mean_variance
            terms.update(mean=zeros, variance=prior + extra, numerator=zeros, denominator=zeros, weight_sum=zeros,
                         negative=zeros, absolute=zeros, weights=None, n_samples=0)
            return terms
        p = phi @ block.projected_basis.T
        mean = phi @ block.mean_coefficients
        variance = prior - (p ** 2).sum(dim=1)
        q = p
        if block.whitened_ones is not None:
            gap = 1. - p @ block.whitened_ones            # 1 - sum of simple-kriging weights
            q = p + block.kappa * gap[:, None] * block.whitened_ones[None, :]
            mean = mean + block.kappa * gap * block.mean_offset
            variance = variance + block.kappa * gap ** 2
        weights = q @ block.whitener.T
        terms.update(mean=mean, variance=variance.clamp_min(0), numerator=(q * p).sum(dim=1),
                     denominator=(q ** 2).sum(dim=1), weight_sum=weights.sum(dim=1),
                     negative=(-weights).clamp_min(0).sum(dim=1), absolute=weights.abs().sum(dim=1),
                     weights=weights if with_weights else None, n_samples=len(block.indices))
        return terms

    def _validate_groups(self, groups):
        if isinstance(groups, np.ndarray) and groups.ndim == 1 and groups.dtype != object:
            raise ValueError("groups must be a sequence of active-node index arrays, not one flat array")
        validated = []
        for group in groups:
            group = np.asarray(group)
            if group.ndim != 1 or not len(group):
                raise ValueError("Each group must be a non-empty 1-D array of active-node indices")
            validated.append(self.simulator._validate_indices(group))
        if not validated:
            raise ValueError("At least one group is required")
        return validated

    def _group_terms(self, groups, chunk_size):
        """Aggregate per-component averaged rows into group-level kriging terms (numpy float64).

        Groups are processed in batches of about ``chunk_size`` member nodes, so the
        temporary storage is bounded by ``chunk_size x 2F`` whatever the number of groups.
        """
        chunk_size = positive_integer(chunk_size, 'chunk_size')
        groups = self._validate_groups(groups)
        sizes = np.array([len(group) for group in groups])
        keys = ('mean', 'variance', 'prior', 'numerator', 'denominator', 'weight_sum', 'negative', 'absolute')
        totals = {key: np.zeros(len(groups)) for key in keys}
        first = 0
        while first < len(groups):
            stop = first + max(1, int(np.searchsorted(np.cumsum(sizes[first:]), chunk_size, side='right')))
            self._accumulate_groups(groups, sizes, first, stop, chunk_size, totals)
            first = stop
        totals['mean'] += self.mean
        return totals

    def _accumulate_groups(self, groups, sizes, first, stop, chunk_size, totals):
        simulator, torch = self.simulator, self.torch
        members = np.concatenate(groups[first:stop])
        owner = np.repeat(np.arange(first, stop), sizes[first:stop])
        pairs, inverse = np.unique(np.column_stack([owner, simulator._component_ids[members]]), axis=0,
                                   return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        counts = np.bincount(inverse, minlength=len(pairs))
        share = counts / sizes[pairs[:, 0]]
        with torch.no_grad():
            sums = torch.zeros((len(pairs), self.n_features), dtype=torch.float64, device=simulator.device)
            for start in range(0, len(members), chunk_size):
                rows = torch.as_tensor(inverse[start:start + chunk_size], device=simulator.device)
                sums.index_add_(0, rows, simulator._basis(members[start:start + chunk_size]).to(torch.float64))
            averages = sums / torch.as_tensor(counts, dtype=torch.float64, device=simulator.device)[:, None]
            for component in np.unique(pairs[:, 1]):
                chosen = np.flatnonzero(pairs[:, 1] == component)
                terms = self._row_terms(component, averages[torch.as_tensor(chosen, device=simulator.device)])
                w = share[chosen]
                target = pairs[chosen, 0]
                for key, power in (('mean', 1), ('weight_sum', 1), ('negative', 1), ('absolute', 1),
                                   ('variance', 2), ('prior', 2), ('numerator', 2), ('denominator', 2)):
                    np.add.at(totals[key], target, w ** power * terms[key].cpu().numpy())

    def weights(self, nodes, *, chunk_size=8192):
        """Kriging weights ``(len(nodes), n_observations)``, columns in observation input order.

        The posterior mean at node ``x`` is ``mean + weights[x] @ (values - mean)``.
        Observations in another geological component get exactly 0.
        """
        simulator, torch = self.simulator, self.torch
        chunk_size = positive_integer(chunk_size, 'chunk_size')
        nodes = simulator._validate_indices(nodes)
        result = np.zeros((len(nodes), len(self.observation_values)))
        components = simulator._component_ids[nodes]
        with torch.no_grad():
            for component, block in self._blocks.items():
                rows = np.flatnonzero(components == component)
                for start in range(0, len(rows), chunk_size):
                    chosen = rows[start:start + chunk_size]
                    phi = simulator._basis(nodes[chosen]).to(torch.float64)
                    weights = self._row_terms(component, phi, with_weights=True)['weights']
                    result[np.ix_(chosen, block.indices)] = weights.cpu().numpy()
        return result

    def block_moments(self, groups, *, chunk_size=8192):
        """Posterior mean and variance of the average over each group of active nodes.

        ``groups`` is a sequence of active-node index arrays; a group may straddle
        components (each contributes with its share ``n_c / n``). The variance is
        the block (panel) estimation variance, excluding measurement error, and
        includes the mean uncertainty when ``unknown_mean_variance`` is set.
        Returns ``(mean, variance)``, each ``(n_groups,)``.
        """
        totals = self._group_terms(groups, chunk_size)
        return totals['mean'], totals['variance']

    def kriging_efficiency(self, groups):
        """``(prior block variance - block variance) / prior block variance`` per group (C6).

        The prior block variance is that of the stationary field only (constant
        feature excluded), ``sum_c w_c**2 |phi_Bc|**2``. It can be negative under an
        unknown mean with poor data; NaN where the prior block variance is 0.
        """
        return self._efficiency(self._group_terms(groups, 8192))

    def slope_of_regression(self, groups):
        """``(lambda . c_oB) / (lambda^T (C_oo + N) lambda)`` per group (C6 frozen rule).

        NaN under simple kriging (identically 1 there, so not informative) and
        where the denominator is 0 (no observations reach the group).
        """
        return self._slope(self._group_terms(groups, 8192))

    @staticmethod
    def _efficiency(totals):
        prior = totals['prior']
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(prior > 0, (prior - totals['variance']) / np.where(prior > 0, prior, 1.), np.nan)

    def _slope(self, totals):
        denominator = totals['denominator']
        if self.unknown_mean_variance is None:
            return np.full(len(denominator), np.nan)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(denominator > 0, totals['numerator'] / np.where(denominator > 0, denominator, 1.), np.nan)

    def diagnostics_for(self, nodes, *, chunk_size=8192):
        """C6 point-support diagnostics at active nodes, shaped ``(len(nodes),)``.

        Per-node keys: ``kriging_variance``, ``kriging_efficiency``,
        ``slope_of_regression`` (NaN under simple kriging), ``sum_of_weights``,
        ``negative_weight_fraction`` (NaN without weights), ``n_samples`` (every
        observation in the node's component; no weight threshold) and ``n_holes``
        (NaN: hole ids are not known to the engine). Metadata keys:
        ``estimation_method``, ``support='point'`` and ``n_features``.
        """
        simulator, torch = self.simulator, self.torch
        chunk_size = positive_integer(chunk_size, 'chunk_size')
        nodes = simulator._validate_indices(nodes)
        keys = ('mean', 'variance', 'prior', 'numerator', 'denominator', 'weight_sum', 'negative', 'absolute')
        totals = {key: np.zeros(len(nodes)) for key in keys}
        n_samples = np.zeros(len(nodes))
        components = simulator._component_ids[nodes]
        with torch.no_grad():
            for component in np.unique(components):
                rows = np.flatnonzero(components == component)
                for start in range(0, len(rows), chunk_size):
                    chosen = rows[start:start + chunk_size]
                    terms = self._row_terms(component, simulator._basis(nodes[chosen]).to(torch.float64))
                    for key in keys:
                        totals[key][chosen] = terms[key].cpu().numpy()
                    n_samples[chosen] = terms['n_samples']
        with np.errstate(divide='ignore', invalid='ignore'):
            negative_fraction = np.where(totals['absolute'] > 0,
                                         totals['negative'] / np.where(totals['absolute'] > 0, totals['absolute'], 1.),
                                         np.nan)
        return dict(kriging_variance=totals['variance'], kriging_efficiency=self._efficiency(totals),
                    slope_of_regression=self._slope(totals), sum_of_weights=totals['weight_sum'],
                    negative_weight_fraction=negative_fraction, n_samples=n_samples,
                    n_holes=np.full(len(nodes), np.nan), estimation_method=self.estimation_method,
                    support='point', n_features=self.n_features)

    def _coefficients(self, seed, component, first, stop):
        simulator, torch = self.simulator, self.torch
        coefficients = simulator._draw_coefficients(seed, component, first, stop)
        block = self._blocks.get(component)
        if block is None:
            return coefficients
        # A separate RNG stream is essential: observed noise is independent of
        # the unconditional coefficients, while prior draws remain seed-matched.
        noise = np.stack([
            np.random.default_rng(np.random.SeedSequence([seed, component, realization, 1])).normal(size=len(block.indices))
            for realization in range(first, stop)
        ])
        noise = torch.as_tensor(noise, dtype=torch.float64, device=simulator.device) * block.noise_std
        coefficients = coefficients.to(torch.float64)
        index = torch.as_tensor(block.indices, device=simulator.device)
        residual = self._centered[index] - coefficients @ block.basis.T - noise
        coefficients += (residual @ block.whitener) @ block.projected_basis
        return coefficients.to(simulator.dtype)

    def _unknown_mean_coefficients(self, seed, component, first, stop):
        """Matheron update with the per-component constant feature (``unknown_mean_variance`` set).

        Returns ``(coefficients (R, 2F), offsets (R,))`` in the simulator dtype, the
        offsets being the constant feature's contribution ``sqrt(v) c``. With
        ``z = W^T r`` and ``z' = z - kappa (z . W^T 1) W^T 1`` (so that ``W z' = K^+ r``,
        ``K = C_oo + N + v 1 1^T``), the update is ``da = P^T z'`` and
        ``d(offset) = v (W^T 1) . z'``.
        """
        simulator, torch = self.simulator, self.torch
        variance = self.unknown_mean_variance
        coefficients = simulator._draw_coefficients(seed, component, first, stop).to(torch.float64)
        offsets = np.array([
            np.random.default_rng(np.random.SeedSequence([seed, component, realization, 3])).normal()
            for realization in range(first, stop)
        ])
        offsets = torch.as_tensor(offsets * np.sqrt(variance), dtype=torch.float64, device=simulator.device)
        block = self._blocks.get(component)
        if block is not None:
            noise = np.stack([
                np.random.default_rng(np.random.SeedSequence([seed, component, realization, 1])).normal(size=len(block.indices))
                for realization in range(first, stop)
            ])
            noise = torch.as_tensor(noise, dtype=torch.float64, device=simulator.device) * block.noise_std
            index = torch.as_tensor(block.indices, device=simulator.device)
            # The prior offset c (of order sqrt(v)) is kept out of the residual and
            # handled analytically, so a large v causes no cancellation:
            # with r = r0 - c 1, z' = z0' - c W^T 1 / (1 + v S) and the new offset is
            # c / (1 + v S) + kappa (z0 . W^T 1), using v (1 - kappa S) = kappa.
            residual = self._centered[index] - coefficients @ block.basis.T - noise
            z = residual @ block.whitener
            along = z @ block.whitened_ones
            damping = block.kappa / variance                  # 1 / (1 + v S)
            z = z - (block.kappa * along + damping * offsets)[:, None] * block.whitened_ones[None, :]
            coefficients = coefficients + z @ block.projected_basis
            offsets = damping * offsets + block.kappa * along
        return coefficients.to(simulator.dtype), offsets.to(simulator.dtype)

    def iter_simulate(self, *, realizations=1, seed=0, point_chunk_size=8192,
                      realization_batch_size=16, output_device='cpu'):
        """Yield grid and observation draws; mean/noise are fixed at preparation."""
        realizations = positive_integer(realizations, 'realizations')
        point_chunk_size = positive_integer(point_chunk_size, 'point_chunk_size')
        realization_batch_size = positive_integer(realization_batch_size, 'realization_batch_size')
        np.random.SeedSequence(seed)
        simulator, torch = self.simulator, self.torch
        components = [(int(component), np.flatnonzero(simulator._component_ids == component))
                      for component in np.unique(simulator._component_ids)]
        for first in range(0, realizations, realization_batch_size):
            stop = min(first + realization_batch_size, realizations)
            values = torch.empty((stop - first, len(simulator._coordinates)), dtype=simulator.dtype, device=output_device)
            observed = torch.empty((stop - first, len(self.observation_values)), dtype=simulator.dtype, device=output_device)
            with torch.no_grad():
                for component, nodes in components:
                    if self.unknown_mean_variance is None:
                        coefficients = self._coefficients(seed, component, first, stop)
                        shift = self.mean
                    else:
                        coefficients, offsets = self._unknown_mean_coefficients(seed, component, first, stop)
                        shift = offsets[:, None] + self.mean
                    for start in range(0, len(nodes), point_chunk_size):
                        indices = nodes[start:start + point_chunk_size]
                        chunk = coefficients @ simulator._basis(indices).T + shift
                        index = torch.as_tensor(indices, device=values.device)
                        values[:, index] = chunk.to(values.device)
                    if component in self._blocks:
                        block = self._blocks[component]
                        chunk = coefficients @ block.basis.to(simulator.dtype).T + shift
                        index = torch.as_tensor(block.indices, device=observed.device)
                        observed[:, index] = chunk.to(observed.device)
            yield ConditionalGaussianRealizations(values, self.embedding, first,
                                                   dict(self._metadata, seed=int(seed)), observed)

    def simulate(self, *, realizations=1, output_device='cpu', **kwargs):
        """Materialize conditional draws, retaining values at observation locations."""
        realizations = positive_integer(realizations, 'realizations')
        values = self.torch.empty((realizations, len(self.simulator._coordinates)),
                                  dtype=self.simulator.dtype, device=output_device)
        observed = self.torch.empty((realizations, len(self.observation_values)),
                                    dtype=self.simulator.dtype, device=output_device)
        metadata = {}
        for batch in self.iter_simulate(realizations=realizations, output_device=output_device, **kwargs):
            start = batch.realization_start
            values[start:start + len(batch.values)] = batch.values
            observed[start:start + len(batch.values)] = batch.observation_values
            metadata = batch.metadata
        return ConditionalGaussianRealizations(values, self.embedding, metadata=metadata, observation_values=observed)

    def moments(self, *, point_chunk_size=8192, output_device='cpu'):
        """Analytical posterior mean/variance of the latent field, without sampling.

        Variance excludes measurement error. Positive-noise observations retain
        uncertainty; exact observations have zero variance to numerical precision.
        With ``unknown_mean_variance`` set the variance includes the mean uncertainty.
        """
        point_chunk_size = positive_integer(point_chunk_size, 'point_chunk_size')
        simulator, torch = self.simulator, self.torch
        mean = torch.empty(len(simulator._coordinates), dtype=simulator.dtype, device=output_device)
        variance = torch.empty_like(mean)
        with torch.no_grad():
            for component in np.unique(simulator._component_ids):
                nodes = np.flatnonzero(simulator._component_ids == component)
                block = self._blocks.get(int(component))
                for start in range(0, len(nodes), point_chunk_size):
                    indices = nodes[start:start + point_chunk_size]
                    basis = simulator._basis(indices).to(torch.float64)
                    mu = torch.full((len(indices),), self.mean, dtype=torch.float64, device=simulator.device)
                    var = (basis ** 2).sum(dim=1)
                    if block is not None:
                        mu += basis @ block.mean_coefficients
                        projected = basis @ block.projected_basis.T
                        var -= (projected ** 2).sum(dim=1)
                        if block.whitened_ones is not None:
                            gap = 1. - projected @ block.whitened_ones
                            mu += block.kappa * gap * block.mean_offset
                            var += block.kappa * gap ** 2
                    elif self.unknown_mean_variance is not None:
                        var += self.unknown_mean_variance
                    index = torch.as_tensor(indices, device=mean.device)
                    mean[index] = mu.to(device=mean.device, dtype=mean.dtype)
                    variance[index] = var.clamp_min(0).to(device=variance.device, dtype=variance.dtype)
        return GaussianMoments(mean, variance, self.embedding, dict(self._metadata))
