import scipy.stats as sts
import numpy as np
import matplotlib.pyplot as plt

# 1. THE PRIOR (Mula sa Page 2-4 ng PDF)
# Gumagawa ng 50 points sa pagitan ng 1.65m at 1.8m
mu = np.linspace(1.65, 1.8, num=50)

# Uninformative Prior (Uniform Distribution)
uniform_prior = sts.uniform.pdf(mu, loc=1.65, scale=0.15)

# Informative Prior (Beta Distribution - skewed)
beta_prior = sts.beta.pdf(mu, a=2, b=5, loc=1.65, scale=0.15)

# Visualizing the Prior (Page 5 ng PDF)
plt.figure(figsize=(10, 5))
plt.plot(mu, uniform_prior, label='Uniform Prior')
plt.plot(mu, beta_prior, label='Beta Prior')
plt.title('Prior Distributions')
plt.xlabel('Mean Height (m)')
plt.ylabel('Density')
plt.legend()
plt.show()

# 2. THE LIKELIHOOD (Mula sa Page 9-11 ng PDF)
# Halimbawa ng data: measurement na 1.7m
data = 1.7
likelihood = sts.norm.pdf(data, loc=mu, scale=0.1)

plt.figure(figsize=(10, 5))
plt.plot(mu, likelihood, color='green', label='Likelihood')
plt.title('Likelihood Function')
plt.legend()
plt.show()

# 3. THE POSTERIOR (Mula sa Page 15-17 ng PDF)
unnormalized_posterior = likelihood * beta_prior

plt.figure(figsize=(10, 5))
plt.plot(mu, unnormalized_posterior, color='purple', label='Posterior')
plt.title('Posterior Distribution')
plt.legend()
plt.show()