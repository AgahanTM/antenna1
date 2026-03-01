# ==========================================================
# Install (only needed in Colab)
# !pip install gpytorch
# ==========================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import gpytorch
import torch
import matplotlib.pyplot as plt
import seaborn as sns

# Plot style
sns.set_theme("notebook", palette="bright")
sns.set_style(rc={
    'figure.facecolor': 'white',
    "font.family": "serif",
    "font.serif": ["Times New Roman"]
})

# ==========================================================
# Kernel (2 output dimensions)
# ==========================================================

# kernel = gpytorch.kernels.RBFKernel(ard_num_dims=4)
kernel = gpytorch.kernels.RQKernel(ard_num_dims=4)


# ==========================================================
# Multitask GP Model
# ==========================================================

class MultitaskGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(MultitaskGPModel, self).__init__(train_x, train_y, likelihood)

        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=2
        )

        self.covar_module = gpytorch.kernels.MultitaskKernel(
            kernel, num_tasks=2, rank=1
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)


# ==========================================================
# Training Function
# ==========================================================

def train(training_iter, model, mll, y_train, X_train):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    for i in range(training_iter):
        optimizer.zero_grad()

        output = model(torch.from_numpy(X_train).float())
        loss = -mll(output, torch.from_numpy(y_train).float())

        loss.backward()

        if i % 50 == 0:
            print(f"Iter {i+1}/{training_iter} - Loss: {loss.item():.3f}")

        optimizer.step()

    return model


# ==========================================================
# Utility Functions
# ==========================================================

def relative_error(y_true, y_pred):
    y_true = y_true[..., None]
    y_pred = y_pred[..., None]
    return np.mean(np.abs(y_true - y_pred) / y_true, axis=-1)


def predict_new(model, likelihood, X_test):
    model.eval()
    likelihood.eval()

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        test_x = torch.from_numpy(X_test).float()
        observed_pred = likelihood(model(test_x))
        return observed_pred.mean.numpy()


# ==========================================================
# Plot Functions
# ==========================================================

def plot_results_log(y_test, mean):
    x = np.linspace(min(y_test[:, 0]), max(y_test[:, 0]), 100)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].scatter(y_test[:, 0], mean[:, 0])
    ax[0].set_title(r'$f_1$ in log scale')
    ax[0].set_xlabel('True / log')
    ax[0].set_ylabel('Predicted / log')
    ax[0].plot(x, x, color='red', label="pred = test")
    ax[0].legend()

    ax[1].scatter(y_test[:, 1], mean[:, 1])
    ax[1].set_title(r'$\Delta f$ in log scale')
    ax[1].set_xlabel('True')
    ax[1].set_ylabel('Predicted')

    x = np.linspace(min(y_test[:, 1]), max(y_test[:, 1]), 100)
    ax[1].plot(x, x, color='red', label="pred = test")
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("results_log_scale.png", dpi=300)
    plt.show()
    plt.close()

def plot_results(y_test, mean):
    y_test = np.exp(y_test)
    mean = np.exp(mean)

    x = np.linspace(min(y_test[:, 0]), max(y_test[:, 0]), 100)
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].scatter(y_test[:, 0], mean[:, 0])
    ax[0].set_title(r'f_1')
    ax[0].set_xlabel('True / Hz')
    ax[0].set_ylabel('Predicted / Hz')
    ax[0].plot(x, x, color='red', label="pred = test")
    ax[0].set_yscale('log')
    ax[0].legend()

    ax[1].scatter(y_test[:, 1], mean[:, 1])
    ax[1].set_title(r'$\Delta f$')
    ax[1].set_xlabel('True')
    ax[1].set_ylabel('Predicted')

    x = np.linspace(min(y_test[:, 1]), max(y_test[:, 1]), 100)
    ax[1].plot(x, x, color='red', label="pred = test")
    ax[1].set_yscale('log')
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("results_linear_scale.png", dpi=300)
    plt.show()
    plt.close()


def plot_errors(y_test, mean):
    y_test_lin = np.exp(y_test)
    mean_lin = np.exp(mean)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    ax[0].set_title("Relative error")
    ax[0].plot(relative_error(y_test_lin[:, 0], mean_lin[:, 0]), label='f1')
    ax[0].plot(relative_error(y_test_lin[:, 1], mean_lin[:, 1]), label='delta f')
    ax[0].set_xlabel('Sample')
    ax[0].legend()

    ax[1].plot(relative_error(y_test[:, 0], mean[:, 0]), label='f1')
    ax[1].plot(relative_error(y_test[:, 1], mean[:, 1]), label='delta f')
    ax[1].set_xlabel('Sample')
    ax[1].set_ylabel('Relative error')
    ax[1].set_title('Relative error log scale')
    ax[1].legend()

    plt.tight_layout()
    plt.savefig("relative_errors.png", dpi=300)
    plt.show()
    plt.close()


# ==========================================================
# Main Function
# ==========================================================

def main():
    data = pd.read_excel(
        "https://docs.google.com/spreadsheets/d/1G7SvfLpUH2jcEu36fYPFs0D3qDzpxOk5/export?format=xlsx",
        engine='openpyxl'
    )

    data = data.dropna()

    X = data.iloc[:, 1:5].values
    X_max = X.max(0)
    X = X / X_max

    f1 = np.log(data["f1(Hz)"]).values
    delta_f1 = np.log(data["deltaf1=f2-f1"].values)

    Y = np.stack((f1, delta_f1), axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=0, shuffle=True
    )

    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2)

    model = MultitaskGPModel(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float(),
        likelihood
    )

    model.train()
    likelihood.train()

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    model = train(500, model, mll, y_train, X_train)

    mean = predict_new(model, likelihood, X_test)

    print(f"lengthscale: {model.covar_module.data_covar_module.lengthscale.detach().numpy()}")
    print(f"mean relative error: {np.mean(relative_error(y_test, mean))}")

    plot_results(y_test, mean)
    plot_results_log(y_test, mean)
    plot_errors(y_test, mean)

    return model, likelihood, X_max


# ==========================================================
# Run Script + Predict New Antenna
# ==========================================================

if __name__ == "__main__":

    model, likelihood, X_max = main()

    # ======================================================
    # NEW ANTENNA PREDICTION
    # ======================================================

    # [Angle (Degree), Height (cm), Turns (number), Base radius (cm)]
    new_antenna = np.array([16., 40., 5., 10.])[None, :]
    new_antenna /= X_max

    new_antenna_prediction = predict_new(model, likelihood, new_antenna)

    print("------------------------------------------------------------------")
    print(f"[Angle, Height, Turns, Base radius] = {new_antenna * X_max}")
    print(
        f"new antenna prediction: "
        f"f1={np.exp(new_antenna_prediction[0,0]):.1e}, "
        f"deltaf={np.exp(new_antenna_prediction[0,1]):.1e}"
    )
