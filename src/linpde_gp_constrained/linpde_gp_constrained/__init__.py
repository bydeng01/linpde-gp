"""
linpde_gp_constrained: integration layer between linpde-gp (Pförtner et al.,
arXiv 2212.12474) and gp_constr (Agrell, JMLR 2019).

Contents
--------
ConstrainedLinPDEPosterior
    The end-user-facing wrapper. Conditions a linpde-gp posterior u | E on a
    list of inequality constraints C and exposes constrained posterior
    means and samples. Internally builds the kernel adapter and a
    populated ``gp_constr.GPmodel``; folds m_E into the inequality bounds
    automatically; re-adds m_E on output.

InequalityConstraint
    Dataclass describing one constraint a ≤ L_ineq u(X_v) ≤ b. Supported
    operators: identity (boundedness) and first-order single-axis partial
    derivatives.

LinPDEKernelAdapter
    Wraps a linpde-gp ConditionalGaussianProcess so it can be passed to
    gp_constr's GPmodel. Translates between the two libraries' kernel APIs.

PriorKernelAdapter
    A subclass of LinPDEKernelAdapter that exposes a *prior* GP (no equality
    conditioning) under the same kernel API. Used for the inequality-only arm
    of the 3-way ablation (equality-only vs inequality-only vs both).

transform_bounds_for_zero_mean
    Shifts the inequality bounds by L_ineq m_E, so that gp_constr can work with
    a zero-mean GP.

Design notes
------------
The integration is a thin wrapper and does not modify linpde-gp or gp_constr.

Equality-side hyperparameters must be fitted and frozen before the adapter is
built. The adapter raises NoHyperparamOptimization if gp_constr's optimize()
reaches set_params / get_params / K_gradients.
"""

from .constrained_posterior import ConstrainedLinPDEPosterior, InequalityConstraint
from .kernel_adapter import (
    LinPDEKernelAdapter,
    NoHyperparamOptimization,
    PriorKernelAdapter,
)
from .mean_handling import transform_bounds_for_zero_mean
from .pde_equality_posterior import (
    make_pde_collocation_posterior,
    make_pde_equality_posterior,
)

__all__ = [
    "ConstrainedLinPDEPosterior",
    "InequalityConstraint",
    "LinPDEKernelAdapter",
    "NoHyperparamOptimization",
    "PriorKernelAdapter",
    "make_pde_collocation_posterior",
    "make_pde_equality_posterior",
    "transform_bounds_for_zero_mean",
]
