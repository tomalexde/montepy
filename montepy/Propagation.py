import numpy as np


#Monte Carlo propagation
def Propagate(func: callable, input: tuple, n_samples: int = 10000) -> tuple[float, float, float]:
    '''Propagate uncertainty from two input variables through a function via Monte Carlo sampling.
    
    Parameters
    ----------
    func : callable
        Function taking n array-like inputs ``(x_samples, y_samples, z_samples,...)``
        and returning evaluated output values.
    input : Tuple of DataDistribution 
        A tuple of ``DataDistribution`` subclass instances used as the
        input variables for ``func``.
    n_samples : int, optional
        Number of draws to generate for each input variable.
        Defaults to ``10000``.
    
    Returns
    -------
    f_mean : float
        Sample mean of the propagated output values
    f_std : float
        Sample standard deviation of the propagated output values
    mean_error : float
        Standard error on ``f_mean``, computed as ``np.std(f_samples) / np.sqrt(n_samples)``.
    
    Examples
    --------
    Propagate a Gaussian Normal raised to the power of a Poisson:

    >>> from montepy import Propagate, NormalDistribution, PoissonDistribution
    >>> norm_mean, norm_std, lam = 5, 1, 7
    >>> distribution0 = NormalDistribution(norm_mean, norm_std)
    >>> distribution1 = PoissonDistribution(lam)
    >>> mean, std, err = Propagate(
    ...     lambda x, y: x**y,
    ...     (distribution0,
    ...     distribution1),
    ...     n_samples=10000,
    ... )

    Bootstrapping:

    >>> import numpy as np
    >>> from Montepy import Propagate, EmpiricalDistribution
    >>> data = [5,4,6,4,5,7,8,3,10,4,6,9,10,20]
    >>> generator = np.random.choice
    >>> distribution = EmpiricalDistribution(data, generator)
    >>> mean, std, err = Propagate(
    ...     lambda x: x**(1/2),
    ...     (distribution,),
    ...     n_samples=10000,
    ... )
    '''
    func_input = tuple(sample.generate(n_samples) for sample in input)
    f_samples = func(*func_input)

    f_mean = np.mean(f_samples)
    f_std = np.std(f_samples)
    mean_error = np.std(f_samples) / np.sqrt(n_samples)
    return (f_mean, f_std, mean_error)