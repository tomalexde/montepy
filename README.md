# Montepy

Easy of use Monte Carlo propagation 

# Contents

- [Purpose](#purpose)
- [Installation](#installation)
- [Dependencies](#dependencies)
- [Usage](#usage)
    - [Examples](#examples)

### Purpose

---

Allows for customizable distributions through the class ``DataDistribution``. While propagation is done through the ``Propagate`` function, it can take any instance or subclass instance of ``DataDistribution``, which allows you to design your custom ditribution of data to propagate (see [Usage](#usage)).

### Installation

---

```bash
$ git clone https://github.com/tomalexde/montepy.git
$ cd montepy
$ pip install .
```

### Dependencies

---

- `numpy`

### Usage

---

For propagation use ``Propagate``, it takes three parameters, a function taking n array-like inputs ``(x_samples, y_samples, z_samples,...)``, a tuple of ``DataDistribution`` subclass instances used as the input variables for the function, and an optional ``n_samples``, which defaults to ``10000``.

Guassian (normal), poisson, and uniform distributions are already implemented as ``DataDistribution`` subclasses as ``NormalDistrubtion``, ``PoissonDistribution``, and ``UniformDistribution``.
For a custom distribution generated from a model or defined function use ``ModelDistribution``, it has only one attribute ``model``, which it calls, setting expected parameter `size` to ``n_samples``.
For bootscraping use ``EmpiricalDistribution``, it has two attributes, data and generator, a random generator (ex. numpy.random.choice) with two parameters data and size.


#### Examples

---

Propagate a Gaussian Normal raised to the power of a Poisson:

```python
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
```

Bootstrapping:

```python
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
```