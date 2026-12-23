import numpy as np


def mse_loss(preds, targets):
    """Mean squared error between predictions and targets."""
    return float(np.mean((preds - targets) ** 2))


def param_shift_grad(predict_fn, w, targets):
    """Exact d(MSE)/dw using the parameter-shift rule plus the chain rule."""
    preds = predict_fn(w)
    shift = np.pi / 2.0
    df_dw = 0.5 * (predict_fn(w + shift) - predict_fn(w - shift))
    return float(np.mean(2.0 * (preds - targets) * df_dw))


def param_shift_grad_vec(predict_fn, params, targets):
    """Exact grad_params MSE using the parameter-shift rule + chain rule."""
    params = np.asarray(params, dtype=float)
    residual_factor = 2.0 * (predict_fn(params) - targets)
    shift = np.pi / 2.0
    grad = np.zeros_like(params)
    for k in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[k] += shift
        p_minus[k] -= shift
        df_dk = 0.5 * (predict_fn(p_plus) - predict_fn(p_minus))
        grad[k] = float(np.mean(residual_factor * df_dk))
    return grad


def train_scalar(predict_fn, w0, targets, lr, steps, eval_fn=None, eval_targets=None):
    """Run full-batch gradient descent on a single rotation parameter w."""
    w = float(w0)
    ws = [w]
    train_mses = [mse_loss(predict_fn(w), targets)]
    track_eval = eval_fn is not None and eval_targets is not None
    test_mses = [mse_loss(eval_fn(w), eval_targets)] if track_eval else []
    grads = []
    for _ in range(steps):
        g = param_shift_grad(predict_fn, w, targets)
        w = w - lr * g
        ws.append(w)
        grads.append(g)
        train_mses.append(mse_loss(predict_fn(w), targets))
        if track_eval:
            test_mses.append(mse_loss(eval_fn(w), eval_targets))
    return {"w": ws, "grad": grads, "train_mse": train_mses, "test_mse": test_mses}


def train_vec(predict_fn, params0, targets, lr, steps, optimizer="adam"):
    """Run full-batch parameter-shift optimization on a parameter vector."""
    params = np.asarray(params0, dtype=float).copy()
    train_mses = [mse_loss(predict_fn(params), targets)]
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for t in range(1, steps + 1):
        g = param_shift_grad_vec(predict_fn, params, targets)
        if optimizer == "gd":
            params = params - lr * g
        elif optimizer == "adam":
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g**2)
            m_hat = m / (1.0 - beta1**t)
            v_hat = v / (1.0 - beta2**t)
            params = params - lr * m_hat / (np.sqrt(v_hat) + eps)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")
        train_mses.append(mse_loss(predict_fn(params), targets))
    return {"params": params, "train_mse": train_mses}
