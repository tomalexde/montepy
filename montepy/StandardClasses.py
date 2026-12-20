
from .Class import ModelDistribution
import numpy as np

class NormalDistribution(ModelDistribution):
    """
    Normal distribution implemented as a subclass of ``ModelDistribution``.
    Uses numpy's random.normal as a random number generator.

    Attributes
    ----------
    model : Callable
        normal distribution implemented as numpy.random.normal(loc=``self.mean``, scale=``self.std``)
    mean : float
        mean of the normal distribution
    std : float
        standard deviation of the normal distribution

    Methods
    -------
    generate(sample_size):
        returns a ``sample_size`` length numpy array of randomly generated numbers using numpy's random.normal(loc=``self.mean``, scale=``self.std``).
    """

    def __init__(self, mean: float, std: float):
        self.mean = mean
        self.std = std
        self.model = lambda size: np.random.normal(loc=self.mean, scale=self.std, size=size)

class PoissonDistribution(ModelDistribution):
    """
    Poisson distribution implemented as a subclass of ``ModelDistribution`.
    Uses numpy's random.poisson as a random number generator.
    
    Attributes
    ----------
    model : Callable
        poisson distribution implemented as numpy.random.poisson(lam=``self.lam``)
    lam : float
        lambda of the poisson distribution

    Methods
    -------
    generate(sample_size):
        returns a ``sample_size`` length numpy array of randomly generated numbers using numpy's random.poisson(lam=``self.lam``).
    """

    def __init__(self, lam: float):
        self.lam = lam
        self.model = lambda size: np.random.poisson(lam=self.lam, size=size)

class UniformDistribution(ModelDistribution):
    """
    Uniform distribution implemented as a subclass of ``ModelDistribution`.
    Uses numpy's random.uniform as a random number generator.
     
    Attributes
    ----------
    model : Callable
        uniform distribution implemented as numpy.random.uniform(low=``self.low``, high=``self.high``).
    low : float
        starting number for the generating interval [low, high)
    high : float
        ending number for the generating interval [low, high)

    Methods
    -------
    generate(sample_size):
        returns a ``sample_size`` length numpy array of randomly generated numbers using numpy's random.uniform(low=``self.low``, high=``self.high``).
    """

    def __init__(self, low: float, high: float):
        self.low = low
        self.high = high
        self.model = lambda size: np.random.uniform(low=self.low, high=self.high, size=size)
