import random
import numpy as np


def estimate_similarity_transform(A, B):
    """
    Umeyama algorithm
    A, B: (N,3)
    return R (3x3), t (3,), s (scalar)
    """
    assert A.shape == B.shape
    N = A.shape[0]

    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)

    AA = A - mu_A
    BB = B - mu_B

    Sigma = (BB.T @ AA) / N

    U, D, Vt = np.linalg.svd(Sigma)

    S = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1

    R = U @ S @ Vt

    var_A = np.mean(np.sum(AA ** 2, axis=1))
    s = np.trace(np.diag(D) @ S) / var_A

    t = mu_B - s * R @ mu_A

    return R, t, s


def compute_sim3_error(A, B, R, t, s):
    A_trans = (s * (R @ A.T).T) + t
    return np.linalg.norm(A_trans - B, axis=1)


def estimate_similarity_transform_ransac(
    A, B,
    max_iterations=3000,
    inlier_threshold=0.05,
    min_inliers=50
):
    assert A.shape == B.shape
    N = A.shape[0]
    assert N >= 3

    best_inliers = []
    best_model = None

    for _ in range(max_iterations):
        idx = random.sample(range(N), 3)
        A_s = A[idx]
        B_s = B[idx]

        try:
            R, t, s = estimate_similarity_transform(A_s, B_s)
        except:
            continue

        errors = compute_sim3_error(A, B, R, t, s)
        inliers = np.where(errors < inlier_threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_model = (R, t, s)

        if len(best_inliers) > 0.8 * N:
            break

    print("best inliers length: ", len(best_inliers))
    if best_model is None or len(best_inliers) < min_inliers:
        # raise RuntimeError("RANSAC failed")
        print("RANSAC failed")
        return None, None, None, None

    R, t, s = estimate_similarity_transform(
        A[best_inliers], B[best_inliers]
    )

    return R, t, s, best_inliers