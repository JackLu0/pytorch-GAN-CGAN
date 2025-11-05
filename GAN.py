import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
import matplotlib.pyplot as plt

# Data params
data_mean = 4
data_stddev = 1.25

# Model params
g_input_size = 1     # Random noise dimension coming into generator, per output vector
g_hidden_size = 64   # Generator complexity
g_output_size = 1    # size of generated output vector

d_input_size = 300   # Minibatch size - cardinality of distributions
d_hidden_size = 64   # Discriminator complexity
d_output_size = 1    # Single dimension for 'real' vs. 'fake'
minibatch_size = d_input_size

d_learning_rate = 8e-5  # Lower learning rate for discriminator
g_learning_rate = 1.5e-4  # Slightly lower learning rate for generator
optim_betas = (0.5, 0.999)  # Common GAN optimizer betas
num_epochs = 20000
print_interval = 200

d_steps = 1  # 'k' steps in the original GAN paper. Can put the discriminator on higher training freq than generator
g_steps = 1

# ### Uncomment only one of these
#(name, preprocess, d_input_func) = ("Raw data", lambda data: data, lambda x: x)
(name, preprocess, d_input_func) = ("Data and variances", lambda data: decorate_with_diffs(data, 2.0), lambda x: x * 2)

print("Using data [%s]" % (name))

# ##### DATA: Target data and generator input data

def get_distribution_sampler(mu, sigma):
    return lambda n: torch.Tensor(np.random.normal(mu, sigma, (1, n)))  # Gaussian

def get_generator_input_sampler():
    return lambda m, n: torch.rand(m, n)  # Uniform-dist data into generator, _NOT_ Gaussian

# ##### MODELS: Generator model and discriminator model

class Generator(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Generator, self).__init__()
        self.map1 = nn.Linear(input_size, hidden_size)
        self.map2 = nn.Linear(hidden_size, hidden_size)
        self.map3 = nn.Linear(hidden_size, hidden_size)
        self.map4 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.elu(self.map1(x))
        x = F.elu(self.map2(x))
        x = F.elu(self.map3(x))
        return self.map4(x)

class Discriminator(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Discriminator, self).__init__()
        self.map1 = nn.Linear(input_size, hidden_size)
        self.map2 = nn.Linear(hidden_size, hidden_size)
        self.map3 = nn.Linear(hidden_size, hidden_size)
        self.map4 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = F.elu(self.map1(x))
        x = F.elu(self.map2(x))
        x = F.elu(self.map3(x))
        return self.map4(x)

def extract(v):
    return v.data.storage().tolist()

def stats(d):
    return [np.mean(d), np.std(d)]

def decorate_with_diffs(data, exponent):
    mean = torch.mean(data.data, 1, keepdim=True)
    mean_broadcast = torch.mul(torch.ones(data.size()), mean.tolist()[0][0])
    diffs = torch.pow(data - Variable(mean_broadcast), exponent)
    return torch.cat([data, diffs], 1)

d_sampler = get_distribution_sampler(data_mean, data_stddev)
gi_sampler = get_generator_input_sampler()
G = Generator(input_size=g_input_size, hidden_size=g_hidden_size, output_size=g_output_size)
D = Discriminator(input_size=d_input_func(d_input_size), hidden_size=d_hidden_size, output_size=d_output_size)
criterion = nn.BCEWithLogitsLoss()  # Binary cross entropy with logits: applies sigmoid internally
d_optimizer = optim.RMSprop(D.parameters(), lr=d_learning_rate)
g_optimizer = optim.RMSprop(G.parameters(), lr=g_learning_rate)

mean_arr_g, mean_arr_r =[], []
std_arr_g, std_arr_r = [], []
for epoch in range(num_epochs):
    for d_index in range(d_steps):
        # 1. Train D on real+fake
        D.zero_grad()

        #  1A: Train D on real
        d_real_data = Variable(d_sampler(d_input_size))
        d_real_decision = D(preprocess(d_real_data))
        
        # Label smoothing: real samples from 1.0 to 0.9
        real_target = Variable(torch.full((1, 1), 0.9))
        # One-sided label noise: 5% chance to flip real target to 0.0
        if torch.rand(1).item() < 0.05:
            real_target = Variable(torch.zeros(1, 1))
        d_real_error = criterion(d_real_decision, real_target)
        d_real_error.backward() # compute/store gradients, but don't change params

        #  1B: Train D on fake
        d_gen_input = Variable(gi_sampler(minibatch_size, g_input_size))
        d_fake_data = G(d_gen_input).detach()  # detach to avoid training G on these labels
        d_fake_decision = D(preprocess(d_fake_data.t()))
        # Label smoothing: fake samples from 0.0 to 0.1
        fake_target = Variable(torch.full((1, 1), 0.1))
        d_fake_error = criterion(d_fake_decision, fake_target)
        d_fake_error.backward()
        d_optimizer.step()     # Only optimizes D's parameters; changes based on stored gradients from backward()

    for g_index in range(g_steps):
        # 2. Train G on D's response (but DO NOT train D on these labels)
        G.zero_grad()

        gen_input = Variable(gi_sampler(minibatch_size, g_input_size))
        g_fake_data = G(gen_input)
        dg_fake_decision = D(preprocess(g_fake_data.t()))
        # Label smoothing: generator's target (real label) from 1.0 to 0.9
        g_target = Variable(torch.full((1, 1), 0.9))
        g_error = criterion(dg_fake_decision, g_target)

        g_error.backward()
        g_optimizer.step()  # Only optimizes G's parameters

    if epoch % print_interval == 0:
        print("%s: D: %s/%s G: %s (Real: %s, Fake: %s) " % (epoch,
                                                            extract(d_real_error)[0],
                                                            extract(d_fake_error)[0],
                                                            extract(g_error)[0],
                                                            stats(extract(d_real_data)),
                                                            stats(extract(d_fake_data))), flush=True)

# After training, verify the distribution alignment
print("\n--- Verifying distribution alignment ---", flush=True)
# Generate 50,000 samples from G
num_samples = 50000
gen_input = Variable(gi_sampler(num_samples, g_input_size))
generated_samples = G(gen_input).detach().numpy().flatten()

# Calculate mean and standard deviation of generated samples
gen_mean = np.mean(generated_samples)
gen_std = np.std(generated_samples)

# Calculate JS Divergence with target Gaussian distribution
from scipy.stats import entropy

def js_divergence(p, q):
    m = (p + q) / 2
    return (entropy(p, m, base=2) + entropy(q, m, base=2)) / 2

# Create histograms with 50 bins
bins = np.linspace(-1, 10, 51)  # Adjust range based on data distribution
gen_hist, _ = np.histogram(generated_samples, bins=bins, density=True)
target_hist, _ = np.histogram(np.random.normal(data_mean, data_stddev, num_samples), bins=bins, density=True)

# Add a small epsilon to avoid division by zero
epsilon = 1e-10
gen_hist += epsilon
target_hist += epsilon

# Calculate JS Divergence
js_div = js_divergence(gen_hist, target_hist)

# Check if all requirements are met
mean_ok = abs(gen_mean - data_mean) <= 0.15
std_ok = abs(gen_std - data_stddev) <= 0.15
js_ok = js_div <= 0.05

# Save results to file
with open("gan_verification_results.txt", "w") as f:
    f.write("--- Verifying distribution alignment ---\n")
    f.write("Generated samples mean: {:.4f}\n".format(gen_mean))
    f.write("Generated samples std: {:.4f}\n".format(gen_std))
    f.write("Mean difference from target: {:.4f}\n".format(abs(gen_mean - data_mean)))
    f.write("Std difference from target: {:.4f}\n".format(abs(gen_std - data_stddev)))
    f.write("JS Divergence: {:.4f}\n".format(js_div))
    f.write("\n--- Verification Results ---\n")
    f.write("Mean requirement: {}\n".format("PASS" if mean_ok else "FAIL"))
    f.write("Std requirement: {}\n".format("PASS" if std_ok else "FAIL"))
    f.write("JS Divergence requirement: {}\n".format("PASS" if js_ok else "FAIL"))
    if mean_ok and std_ok and js_ok:
        f.write("\n✅ All requirements met!\n")
    else:
        f.write("\n❌ Some requirements not met!\n")

print("Verification results saved to gan_verification_results.txt", flush=True)