# Numerical method

## Iteration

For gradient $g$ and Hessian $H$, solve $Hd=-g$ and backtrack until the gradient norm decreases. If the Newton direction cannot be used, try $-Hg$, a descent direction for the squared gradient norm. The merit function is not the potential itself.

The optional `dogleg` and `regularized` methods seek a reduction of the local model $\|g+Hp\|^2/2$ subject to $\|p\|\leq\Delta$. Dogleg joins the Cauchy and Newton steps and falls back to the Cauchy step if the linear solve fails. The regularized method solves in the symmetric Hessian eigenbasis, discarding eigenvalues at or below machine epsilon times dimension times the largest absolute eigenvalue. A scalar regularization parameter is bracketed and bisected if the minimum-norm unconstrained step exceeds the radius.

The initial radius is 1 and the maximum is 100 (coordinate units). The ratio of actual to predicted merit reduction controls acceptance and radius updates. Rejected trials count toward `max_iter`. All methods use the gradient and optional Newton correction stopping tests. A nonzero residual with no usable trust-region step is reported as `trust_region_stalled`, not as a stationary point. The methods do not guarantee global convergence to a root.

## Tolerances

By default, nonconstant coefficients are divided by their largest absolute magnitude before iteration. Constant terms are omitted from this normalized polynomial. `grad_tol` and `eig_atol` apply to the normalized polynomial; `eig_rtol` is relative to the largest absolute Hessian eigenvalue. The returned function value, gradient norm and eigenvalues are in input units. Use `tolerance_mode="absolute"` to disable normalization.

The optional `x_tol` requires the norm of the undamped Newton correction to be at most the specified coordinate-space tolerance, in addition to the gradient test. This option is supported by the Rust backend only. A failed or nonfinite correction at a gradient-qualified point produces `uncertain_convergence`; a correction that remains too large at exhaustion or stall produces `spatial_tolerance_failure`. Neither is a successful search. A finite correction is a local estimate, not a certified location bound.

## Classification and aggregation

Eigenvalues within `eig_atol + eig_rtol * max(abs(eigenvalues))` of zero produce the label `degenerate`. Otherwise, a positive definite Hessian gives a minimum, a negative definite Hessian a maximum, and a mixed-sign Hessian a saddle. The degenerate label does not determine the local behavior of the potential.

Converged candidates are sorted by residual, then coordinates, and assigned to the first existing representative within `dedup_tol` in Euclidean distance. The representative is retained without averaging. Hit counts measure the number of assigned starts, not basin volumes. This greedy grouping can merge distinct roots or split one root into multiple representatives; its worst-case cost is quadratic.

## Limitations

Uniform coefficient normalization does not remove intrinsic ill-conditioning or guarantee invariance under coordinate changes. Extreme coefficient ratios may cause normalization underflow, which raises an error. Repeated monomials and constant polynomials require care; nonisolated stationary sets are not enumerated. The solver can stall near singular Hessians or miss roots with small attraction basins. A failed search does not imply the absence of a stationary point.

The SciPy reference backend uses MINPACK HYBR with an analytic Jacobian and a separate NumPy polynomial evaluator. It does not implement the same iteration or iteration-budget semantics as the Rust solver.

## Adaptive discovery

The first batch uses half the solve budget (rounded up) for uniform starts.
The second batch uses the remaining budget, reserving up to one quarter
of the total for nearest-neighbor interpolation and local perturbations
of the first batch's stationary points. Proposals are made in box-scaled
coordinates, with at most 64 pilot representatives used for proposal
generation. No known roots or classifications are supplied to the sampler.
When the pilot has no usable points, proposals are uniform.

The selected backend solves and aggregates each batch. The final
merge sorts batch representatives by residual and coordinates, then
combines hits using the same distance tolerance. Because greedy clustering
is not transitive, two-stage aggregation may differ from one-shot
aggregation. The budget counts local solver calls, not gradient evaluations
or elapsed time. The box restricts starts only; returned roots may be outside it.

## Expressions

Expressions are parsed into a restricted instruction sequence and evaluated in Rust.
Forward differentiation uses the product and chain rules to propagate gradients
and Hessians; line searches evaluate first derivatives only. Supported operations
are addition, subtraction, multiplication, division, integer powers from -32 to
32, exponential, sine, cosine and natural logarithm. Invalid intermediate values
are rejected; no domain constraints are imposed on trial steps.

In normalized mode the expression value and derivatives are divided by its
positive reference scale, supplied by the caller (default 1). The scale does
not prevent intermediate overflow or underflow. Returned diagnostics are in
original potential units. Constant terms are not automatically stripped from
expressions. Expressions currently require the native backend.

## Gaussian quantum potentials

For centers `c_i` and bandwidth `sigma`, set `u_i = ||x-c_i||^2/(2 sigma^2)`
and `w_i = exp(min(u)-u_i)`. The returned potential is the weighted mean
of `u_i`, omitting the additive energy constant. With `t_i=(x-c_i)/sigma`,
normalized weights, and centered variables `du_i` and `dt_i`, the gradient
is `(mean(t)-mean(du dt))/sigma`. The Hessian is
`(I + mean((du-2) dt dt^T))/sigma^2`.

Distance differences are evaluated relative to the first center using a
difference-of-squares identity. Centered displacement moments use relative
center coordinates, avoiding subtraction of large common displacements.
The relative exponent prevents simultaneous weight underflow when differences
are finite. Overflow and cancellation remain possible at extreme coordinates. The potential is dimensionless, and
absolute derivative tolerances depend on coordinate units. Use moderate
coordinate magnitudes and a positive finite bandwidth. Centers have equal
weights and a common isotropic bandwidth. The solver is unconstrained and
search results do not certify enumeration.
