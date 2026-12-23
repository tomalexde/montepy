from collections.abc import Callable
from typing import Any
from inspect import signature

class DataDistribution():
    """
    Main class used for generating samples. ``Propagate`` calls ``DataDistribution``'s ``generate`` method with parameter ``size`` to generate samples.

    Methods
    -------
    generate(sample_size):
        Only implemented in subclass instances.
    """

    def generate(self, sample_size: int) -> Any:
        raise NotImplementedError("This method should be implemented in subclasses.")

class ConstantDistribution(DataDistribution):
    """
    Constant distribution implementation as a Subclass of ``DataDistribution``.

    Attributes
    ----------
    value : Any
        the constant value used by the distribution

    Methods
    -------
    generate(sample_size):
        returns a list of length ``sample_size`` with each element being ``self.value``.
    """
    def __init__(self, value: Any):
        self.value = value

    def generate(self, sample_size: int):
        return([self.value] * sample_size)

class EmpiricalDistribution(DataDistribution):
    """
    Empirical distribution implementation as a Subclass of ``DataDistribution``.

    Attributes
    ----------
    data : list
        empirical data to generate samples from
    generator : Callable
        callable random generator (ex. numpy.random.choice) with two parameters data and size

    Methods
    -------
    generate(sample_size):
        returns the output of ``self.generator(self.data, size=sample_size)``.
    """
    def __init__(self, data: list, generator: Callable):
        self.data = data
        if 'size' in signature(generator).parameters:
            self.generator = generator
        else:
            raise TypeError("EmpiricalDistribution requires that generator has keyword parameter size")


    def generate(self, sample_size: int):
        return(self.generator(self.data, size=sample_size))

class ModelDistribution(DataDistribution):
    """    
    Model distribution implementation as a Subclass of ``DataDistribution``. Generates data based on a customizable mode (ex. Gaussian function).

    Attributes
    ----------
    model : Callable
        function called by ``generate`` with parameter size

    Methods
    -------
    generate(sample_size):
        returns the output of ``self.model(size=sample_size)``
    """
    def __init__(self, model: Callable):
        if 'size' in signature(model).parameters:
            self.model = model
        else:
            raise TypeError("ModelDistribution requires that model has keyword parameter size")

    def generate(self, sample_size: int):
        return(self.model(size=sample_size))