import numpy as np
import pnppds.operators as op
import time, torch

from models.denoiser import Denoiser as Denoiser_J
from utils.utils_eval import eval_psnr, eval_ssim

def firmified_denoise(x, denoiser, theta):
    """
    Firmification of the denoiser D:

        F(x) = (1 - theta) * x + theta * D(x)
    """
    if not (0.0 < theta <= 1.0):
        raise ValueError("theta must satisfy 0 < theta <= 1")

    Dx = denoiser.denoise(x)

    return (1.0 - theta) * x + theta * Dx


def scaled_resolvent(z, denoiser, theta, tau,
                      inner_tol=1e-6, inner_max_iter=100):
    """
    Compute the scaled resolvent J_{tau A}(z), where

        A = F^{-1} - I
        F = (1-theta)I + theta D

    using the residual iteration

        u_{k+1} = u_k - eta * (M_tau(u_k) - z),

    where

        M_tau(u) = tau*u + (1-tau)*F(u)
        eta = 2/(1+tau).

    Finally,

        J_{tau A}(z) = F(u_star).
    """
    if tau <= 0.0:
        raise ValueError("tau must be positive")

    eta = 2.0 / (1.0 + tau)
    mu = min(1.0, tau)

    u = z.copy()

    for k in range(inner_max_iter):
        Fu = firmified_denoise(u, denoiser, theta)

        residual = tau * u + (1.0 - tau) * Fu - z
        residual_norm = np.linalg.norm(residual.ravel(), 2)

        # Residual stopping rule:
        # ||M_tau(u)-z|| <= mu_tau * delta
        if residual_norm <= mu * inner_tol:
            return Fu, k + 1, residual_norm

        u = u - eta * residual

    # Maximum number of inner denoiser evaluations reached.
    # Fu and residual_norm correspond to the last evaluated iterate.
    return Fu, inner_max_iter, residual_norm


def test_iter(x_0, x_obsrv, x_true, phi, adj_phi, gamma1, gamma2, alpha_s, alpha_n, myLambda, m1, m2, gammaInADMMStep1, lambydaInStep2, gaussian_nl, sp_nl, poisson_eta, path_prox, max_iter, method="Gaussian-PnPPDS", ch=3, r=1,
              theta=1.0, tau=0.5, inner_tol=1e-6, inner_max_iter=100,
              inner_tol_exponent=0.0):
    # x_0             Initial value
    # x_obsrv         Observed image
    # x_true          Ground-truth image
    # phi, adj_phi    Observation operator and its adjoint operator
    # gamma1, gamma2  Step sizes of PDS
    # alpha_n         Upper bound coefficient in constraint formulations
    # myLambda        Balancing parameter in additive formulations
    # gaussian_nl     Standard deviation of Gaussian noise
    # path_prox       Path to the Gaussian denoiser
    # max_iter        Number of iterations

    x_n = x_0
    y_n = np.zeros(x_0.shape) # 次元が画像と同じ双対変数
    y2_n = np.zeros(x_0.shape)
    s_n = np.zeros(x_0.shape)
    c = np.zeros(max_iter)
    psnr_data = np.zeros(max_iter)
    ssim_data = np.zeros(max_iter)
    evol_data = np.zeros(x_0.shape)

    # Diagnostics for the inner scaled-resolvent solver
    inner_iter_data = np.zeros(max_iter, dtype=int)
    inner_residual_data = np.zeros(max_iter)
    inner_tol_data = np.zeros(max_iter)
    inner_met_tolerance_data = np.zeros(max_iter, dtype=bool)

    denoiser_J = Denoiser_J(file_name=path_prox, ch = ch)

    start_time = time.process_time()
    for i in range(max_iter):
        x_prev = x_n

        if(method == 'Gaussian-PnPPDS'):
            # Plug-and-play Primal-dual spilitting algorithm with FNE DnCNN (Gaussian noise)
            z_n = x_n - tau * (adj_phi(y_n) + y2_n)

            # A positive exponent implements the summable schedule
            # delta_n = C_delta * (n+1)^(-p), p > 1.
            current_inner_tol = inner_tol / ((i + 1) ** inner_tol_exponent)
            x_n, inner_iter, inner_residual = scaled_resolvent(
                z=z_n,
                denoiser=denoiser_J,
                theta=theta,
                tau=tau,
                inner_tol=current_inner_tol,
                inner_max_iter=inner_max_iter
            )

            # Record inner-solver diagnostics for this outer iteration.
            inner_iter_data[i] = inner_iter
            inner_residual_data[i] = inner_residual
            inner_tol_data[i] = current_inner_tol
            inner_met_tolerance_data[i] = (
                inner_residual <= min(1.0, tau) * current_inner_tol
            )
            y_n = y_n + gamma2 * phi(2 * x_n - x_prev)
            y2_n = y2_n + gamma2 * (2 * x_n - x_prev)
            y_n = y_n - gamma2 * op.proj_l2_ball(y_n / gamma2, alpha_n, gaussian_nl, sp_nl, x_obsrv, r)
            y2_n = y2_n - gamma2 * op.proj_C(y2_n / gamma2)

        elif(method == 'Poisson-PnPPDS'):
            # Plug-and-play Primal-dual spilitting algorithm with FNE DnCNN (Poisson noise)
            x_n = denoiser_J.denoise(x_n - gamma1 * (adj_phi(y_n) + y2_n))
            y_n = y_n + gamma2 * phi(2 * x_n - x_prev)
            y2_n = y2_n + gamma2 * (2 * x_n - x_prev)
            y_n = y_n - gamma2 * op.prox_GKL(y_n / gamma2, myLambda / gamma2, poisson_eta, x_obsrv)
            y2_n = y2_n - gamma2 * op.proj_C(y2_n / gamma2)

        else:
            print("Unknown method:", method)
            return x_n, s_n+0.5, c, psnr_data, ssim_data, average_time

        c[i] = np.linalg.norm((x_n - x_prev).flatten(), 2) / np.linalg.norm(x_prev.flatten(), 2)
        psnr_data[i] = eval_psnr(x_true, x_n)
        ssim_data[i] = eval_ssim(x_true, x_n)

    # CUDA synchronization is only valid/needed when running on a CUDA device.
    # The official code called this unconditionally, which breaks CPU-only runs.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end_time = time.process_time()
    average_time = (end_time - start_time)/max_iter

    others_data = {}
    others_data['evol_data'] = evol_data

    # Inner scaled-resolvent diagnostics
    others_data['inner_iter_data'] = inner_iter_data
    others_data['inner_residual_data'] = inner_residual_data
    others_data['inner_tol_data'] = inner_tol_data
    others_data['inner_met_tolerance_data'] = inner_met_tolerance_data
    others_data['total_denoiser_calls'] = int(np.sum(inner_iter_data))

    return x_n, s_n+0.5, c, psnr_data, ssim_data, average_time, others_data
