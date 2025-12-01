#AMS 595 Assignment 6_Implementing Gradient Descent Algorithm (60 pts)
#John Walsh
#Github

# Cell 1
#===========================================================
# Imports and definition of the function f(x) = sqrt(x^2 + 5)
# Then we plot f(x) over the interval [-5, 5].
#===========================================================
pip install numpy
import numpy as np
import matplotlib.pyplot as plt

# Define the function f(x) = sqrt(x^2 + 5)
def f(x):
    """
    Compute f(x) = sqrt(x^2 + 5).

    Parameters
    ----------
    x : float or np.ndarray
        Input point(s) where the function is evaluated.

    Returns
    -------
    float or np.ndarray
        The value of f(x) at the given point(s).
    """
    return np.sqrt(x**2 + 5.0)

# Create a grid of x values over the interval [-5, 5]
x_vals = np.linspace(-5, 5, 400)

# Evaluate f(x) on this grid
f_vals = f(x_vals)

# Plot f(x) vs x
plt.figure(figsize=(8, 5))
plt.plot(x_vals, f_vals, label=r'$f(x) = \sqrt{x^2 + 5}$')
plt.title(r'Plot of $f(x) = \sqrt{x^2 + 5}$ over $[-5, 5]$')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.grid(True)
plt.legend()
plt.show()



#%%
# Cell 2
#===========================================================
# Define the derivative of f(x), implement Gradient Descent,
# choose initial values, run GD for T=50 iterations with
# step size alpha=1, print x_T, and plot f(x_k) vs iteration.
#===========================================================

# Define the derivative f'(x) = x / sqrt(x^2 + 5)
def f_prime(x):
    """
    Compute the derivative f'(x) = x / sqrt(x^2 + 5).

    Parameters
    ----------
    x : float or np.ndarray
        Input point(s) where the derivative is evaluated.

    Returns
    -------
    float or np.ndarray
        The value of f'(x) at the given point(s).
    """
    return x / np.sqrt(x**2 + 5.0)

def gradient_descent_1d(x0, step_size, num_iterations):
    """
    Perform Gradient Descent on the 1D function f(x).

    The update rule is:
        x_{k+1} = x_k - step_size * f'(x_k)

    Parameters
    ----------
    x0 : float
        Initial guess x_0.
    step_size : float
        Step size (learning rate) alpha.
    num_iterations : int
        Number of GD iterations T.

    Returns
    -------
    np.ndarray
        Array of x_k values of length (num_iterations + 1),
        including the initial point x_0.
    """
    # Initialize an array to store x_k values
    x_values = np.zeros(num_iterations + 1)
    x_values[0] = x0

    # GD iteration
    x_current = x0
    for k in range(num_iterations):
        grad = f_prime(x_current)            # compute gradient at current point
        x_next = x_current - step_size * grad  # GD update
        x_values[k + 1] = x_next           # store updated value
        x_current = x_next                 # move to next iteration

    return x_values

#-----------------------------------------------------------
# Set up / assign initial values
#-----------------------------------------------------------

T = 50          # number of iterations
alpha = 1.0     # step size

# CHANGE THIS to match your true last digit:
last_digit = 9  # <--- EXAMPLE: if your ID ends with 9, last_digit = 9

# Compute the initial guess x0 = last_digit / 5 + 1
x0 = last_digit / 5.0 + 1.0

print(f"Using last_digit = {last_digit}, the initial guess x0 is: {x0}")

#-----------------------------------------------------------
# Run gradient descent
#-----------------------------------------------------------

x_k = gradient_descent_1d(x0, alpha, T)

# Report x_T by printing out the value
x_T = x_k[-1]
print(f"After T = {T} iterations with step size alpha = {alpha}, x_T is: {x_T}")
print(f"f(x_T) = {f(x_T)}")

#-----------------------------------------------------------
# Plot f(x_k) values vs. iteration number k
#-----------------------------------------------------------

# Compute f(x_k) for each iteration
f_xk = f(x_k)

# Create iteration indices k = 0, 1, ..., T
k_vals = np.arange(T + 1)

plt.figure(figsize=(8, 5))
plt.plot(k_vals, f_xk, marker='o', label=r'$f(x_k)$')
plt.title(r'Gradient Descent: $f(x_k)$ vs. Iteration Number $k$')
plt.xlabel('Iteration k')
plt.ylabel(r'$f(x_k)$')
plt.grid(True)
plt.legend()
plt.show()





#%%
# Cell 3
#===========================================================
# Multiple step sizes: for each alpha in {5, 3, 1, 0.5},
# run gradient descent, record x_k, and plot
# f(x_{k-1}) - f(x_k) vs. iteration k on a single graph.
#===========================================================

# Create a list containing step sizes
step_sizes = [5.0, 3.0, 1.0, 0.5]

# Initialize a dictionary to store the GD results for each step size
# Key: step size alpha; Value: array of x_k values
gd_results = {}

# Reuse the same initial guess x0 and number of iterations T
for alpha in step_sizes:
    x_values = gradient_descent_1d(x0, alpha, T)
    gd_results[alpha] = x_values

#-----------------------------------------------------------
# Compute f(x_{k-1}) - f(x_k) for each step size
#-----------------------------------------------------------

plt.figure(figsize=(8, 5))

# We will use k = 1, 2, ..., T for plotting f(x_{k-1}) - f(x_k)
k_vals = np.arange(1, T + 1)

for alpha in step_sizes:
    x_vals_alpha = gd_results[alpha]
    # Compute f(x_k) for all k
    f_vals_alpha = f(x_vals_alpha)
    # Compute the differences f(x_{k-1}) - f(x_k)
    # This will have length T (from k=1,...,T)
    diff_vals = f_vals_alpha[:-1] - f_vals_alpha[1:]

    # Plot the curve of the decrease for this step size
    plt.plot(k_vals, diff_vals, marker='o', linestyle='-',
             label=rf'$\alpha = {alpha}$')

plt.title(r'Function Decrease $f(x_{k-1}) - f(x_k)$ vs. Iteration $k$')
plt.xlabel('Iteration k')
plt.ylabel(r'$f(x_{k-1}) - f(x_k)$')
plt.grid(True)
plt.legend()
plt.show()



#Linear Regression with Numpy and Graphing with Matplotlib (30 pts)
#In class, we implemented a linear regression model with one-dimensional features ( $x$-values). However, below, you will find the code for generating synthetic data where the features ( $x$-values) are now two-dimensional.
#**Change the random seed to be the last two digits of your student ID. For example, if your ID is 123456987, change the random seed to be 87.**
#The next step involves performing linear regression on this newly generated data. We will employ the normal equation, a topic covered in class, to determine the coefficients and intercept (weights and bias).
#**Report the parameter values and plot the generated data and the regression plane (in 1D, we have a line, but in 2D, we have a plane).** `numpy.linspace`, `numpy.meshgrid`, and [Surface Plot](https://matplotlib.org/stable/gallery/mplot3d/surface3d.html) methods might be helpful in plotting the plane. You don't have to use them, it is just my suggestions.
#Here are some sample output graphs. Yours do not have to look exactly like mine, it is just for your reference.
#(https://raw.githubusercontent.com/wenhangao21/AMS595-Teaching/main/o4.png)


# Cell 1
#===========================================================
# Linear Regression with Numpy and 3D Graphing with Matplotlib
#===========================================================

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # needed to enable 3D plotting

#-----------------------------------------------------------
# 1. Generate synthetic 2D data
#-----------------------------------------------------------
# Change this to the last two digits of your SB ID.
# Example: if your ID ends with 95, use seed = 95.
seed = 95   # <-- CHANGE THIS for your own ID

np.random.seed(seed)

# Generate 100 random 2D data points, each row is [x1, x2]
X = 2 * np.random.rand(100, 2)

# True underlying relationship:
# y = 4 + 4 * x1 + 0.5 * x2 + noise
# where noise ~ N(0, 1)
y = 4 + 4 * X[:, 0] + 0.5 * X[:, 1] + np.random.randn(100)

print("First 5 samples (X):")
print(X[:5])
print("\nFirst 5 targets (y):")
print(y[:5])


#%%
# Cell 2
#===========================================================
# Solve Linear Regression via the Normal Equation
#===========================================================

#-----------------------------------------------------------
# 2. Add a column of ones to X for the bias term
#-----------------------------------------------------------
# X has shape (100, 2):
#   - column 0: x1
#   - column 1: x2
#
# We build X_b (X "bar") as:
#   X_b = [1  x1  x2]
# so it has shape (100, 3):
#   - column 0: ones (for intercept)
#   - column 1: x1
#   - column 2: x2
#-----------------------------------------------------------

ones_column = np.ones((X.shape[0], 1))
X_b = np.hstack([ones_column, X])

#-----------------------------------------------------------
# 3. Normal Equation:
#    theta = (X^T X)^(-1) X^T y
#-----------------------------------------------------------

# Compute (X^T X)^(-1) X^T y
theta_best = np.linalg.inv(X_b.T @ X_b) @ (X_b.T @ y)

# theta_best is a vector of length 3:
#   theta_best[0] = intercept (bias term)
#   theta_best[1] = coefficient for x1
#   theta_best[2] = coefficient for x2

intercept = theta_best[0]
coef_x1   = theta_best[1]
coef_x2   = theta_best[2]

#-----------------------------------------------------------
# 4. Report the intercept and coefficients
#-----------------------------------------------------------
print("\n=== Learned Parameters from Normal Equation ===")
print(f"Intercept (bias): {intercept:.4f}")
print(f"Coefficient for x1: {coef_x1:.4f}")
print(f"Coefficient for x2: {coef_x2:.4f}")


#%%
# Cell 3
#===========================================================
# Plot the generated data and the regression plane
#===========================================================

# We will make a 3D scatter plot of the data (x1, x2, y)
# and overlay the regression plane defined by:
#   y_hat = intercept + coef_x1 * x1 + coef_x2 * x2
#===========================================================

# Create a new figure with 3D axes
fig = plt.figure(figsize=(9, 6))
ax = fig.add_subplot(111, projection='3d')

#-----------------------------------------------------------
# 1. Scatter plot of the original data
#-----------------------------------------------------------
x1 = X[:, 0]
x2 = X[:, 1]

ax.scatter(x1, x2, y, color='blue', alpha=0.7, label='Data points')

#-----------------------------------------------------------
# 2. Create a grid over the x1-x2 space to plot the plane
#-----------------------------------------------------------
# Define grid limits slightly beyond the data range for nicer visualization
x1_min, x1_max = x1.min() - 0.5, x1.max() + 0.5
x2_min, x2_max = x2.min() - 0.5, x2.max() + 0.5

# Create a meshgrid for x1 and x2
x1_grid, x2_grid = np.meshgrid(
    np.linspace(x1_min, x1_max, 20),
    np.linspace(x2_min, x2_max, 20)
)

# Compute the predicted y values on the grid
y_grid = intercept + coef_x1 * x1_grid + coef_x2 * x2_grid

#-----------------------------------------------------------
# 3. Plot the regression plane
#-----------------------------------------------------------
ax.plot_surface(x1_grid, x2_grid, y_grid,
                alpha=0.4,  # transparency of the surface
                edgecolor='none')

#-----------------------------------------------------------
# 4. Decorating the plot: titles, labels, legend
#-----------------------------------------------------------
ax.set_title("Linear Regression: Data and Fitted Plane", pad=15)
ax.set_xlabel("x1", labelpad=10)
ax.set_ylabel("x2", labelpad=10)
ax.set_zlabel("y", labelpad=10)

# Create a custom entry for the plane in the legend using a proxy artist
# (since plot_surface doesn't automatically add to legend)
from matplotlib.lines import Line2D
plane_proxy = Line2D([0], [0], linestyle="none", marker='s', markersize=10, color='gray', label='Regression plane')

ax.legend(handles=[plane_proxy], loc='best')

plt.show()



#Logistic Regression with Numpy and Graphing with Matplotlib (20 pts)

import numpy as np
import matplotlib.pyplot as plt


# ============================================
# Define the logistic (sigmoid) function
# ============================================
def sigmoid(z):
    """
    Compute the logistic (sigmoid) function.

    Parameters
    ----------
    z : float or np.ndarray
        Input value(s).

    Returns
    -------
    float or np.ndarray
        Sigmoid of z, in the range (0, 1).
    """
    return 1.0 / (1.0 + np.exp(-z))


# ============================================
# Generate training and testing datasets
# ============================================
# For this example, we'll generate a simple 2D binary classification dataset.
# The two classes will be (roughly) linearly separable with some noise.

np.random.seed(0)  # fixed seed for reproducibility

num_samples = 200  # total number of data points
num_features = 2  # 2D input features for easy plotting

# Generate feature matrix X of shape (num_samples, 2)
X = np.random.randn(num_samples, num_features)

# Define "true" parameters for synthetic data generation
# This defines an underlying linear decision boundary:
#   y = 1 if w_true^T x + b_true + noise > 0, else 0
w_true = np.array([2.0, -1.0])
b_true = 0.5

# Generate noisy linear scores
scores = X @ w_true + b_true + 0.5 * np.random.randn(num_samples)

# Generate binary labels y in {0, 1} using the sign of the score
y = (scores > 0).astype(int)

# Split into training and testing sets (e.g., 70% train, 30% test)
split_idx = int(0.7 * num_samples)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# ============================================
# Set hyperparameters and initialize parameters
# ============================================
# We want to choose learning_rate and num_epochs such that
# gradient descent converges to a good approximation of theta*.
#
# Tuning intuition:
# - If learning_rate is too small, convergence is very slow.
# - If learning_rate is too large, the loss can oscillate or diverge.
#
# Empirically for this scale of data, values around 0.05–0.2 tend to work well,
# and a few hundred to a few thousand epochs is enough.
# Here we pick:
learning_rate = 0.1  # tuned to balance convergence speed and stability
num_epochs = 2000  # enough iterations to get close to theta*

# Initialize parameters (weights and bias) to small random values
W = np.zeros(num_features)  # shape: (2,)
b = 0.0  # scalar bias

# To monitor training progress, we store the loss over epochs
loss_history = []

# ============================================
# Start training (Gradient Descent)
# ============================================
# We minimize the binary cross-entropy (log loss):
#   L = -(1/m) * sum [y*log(p) + (1-y)*log(1-p)]
# where p = sigmoid(XW + b).

m = X_train.shape[0]  # number of training samples

for epoch in range(num_epochs):
    # Linear model: z = XW + b
    z = X_train @ W + b

    # Predicted probabilities via sigmoid
    y_hat = sigmoid(z)

    # To avoid log(0), we clip probabilities to a safe range
    eps = 1e-10
    y_hat_clipped = np.clip(y_hat, eps, 1 - eps)

    # Compute binary cross-entropy loss
    loss = - (1.0 / m) * np.sum(
        y_train * np.log(y_hat_clipped) +
        (1 - y_train) * np.log(1 - y_hat_clipped)
    )
    loss_history.append(loss)

    # Compute gradients of loss w.r.t. W and b
    # dL/dW = (1/m) * X^T (y_hat - y)
    # dL/db = (1/m) * sum(y_hat - y)
    error = y_hat - y_train  # shape: (m,)
    dW = (1.0 / m) * (X_train.T @ error)
    db = (1.0 / m) * np.sum(error)

    # Gradient descent parameter update
    W -= learning_rate * dW
    b -= learning_rate * db

    # Optionally, print intermediate progress every N epochs
    if (epoch + 1) % 500 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {loss:.4f}")

print("\nTraining complete.")
print(f"Final loss: {loss_history[-1]:.4f}")
print(f"Learned parameters: W = {W}, b = {b:.4f}")


# ============================================
# Calculate training and testing accuracy
# ============================================

def predict(X, W, b, threshold=0.5):
    """
    Predict binary labels for input data X using learned parameters.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Input feature matrix.
    W : np.ndarray, shape (n_features,)
        Weight vector.
    b : float
        Bias term.
    threshold : float
        Classification threshold for probability.

    Returns
    -------
    np.ndarray
        Predicted labels (0 or 1).
    """
    probs = sigmoid(X @ W + b)
    return (probs >= threshold).astype(int)


# Predictions for training and testing sets
y_train_pred = predict(X_train, W, b)
y_test_pred = predict(X_test, W, b)

# Compute accuracies
train_accuracy = np.mean(y_train_pred == y_train)
test_accuracy = np.mean(y_test_pred == y_test)

print(f"Training accuracy: {train_accuracy * 100:.2f}%")
print(f"Testing accuracy:  {test_accuracy * 100:.2f}%")

# ============================================
# Plot the training dataset and regression decision boundary
# ============================================
# Because we generated 2D data (x1, x2), we can visualize
# the learned decision boundary in the (x1, x2) plane.
#
# The logistic regression decision boundary is defined by:
#   p(y=1 | x) = 0.5  ->  sigmoid(W^T x + b) = 0.5
#   => W^T x + b = 0
# For 2D x = (x1, x2), this becomes:
#   W1 * x1 + W2 * x2 + b = 0
#   => x2 = -(W1/W2) * x1 - b/W2   (assuming W2 != 0)

plt.figure(figsize=(8, 6))

# Plot training points, colored by class
plt.scatter(
    X_train[y_train == 0, 0], X_train[y_train == 0, 1],
    color='blue', label='Class 0 (train)', alpha=0.7
)
plt.scatter(
    X_train[y_train == 1, 0], X_train[y_train == 1, 1],
    color='red', label='Class 1 (train)', alpha=0.7
)

# Create a range of x1 values for plotting the decision boundary line
x1_min, x1_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
x1_vals = np.linspace(x1_min, x1_max, 100)

# Avoid division by zero if W[1] is extremely small
if np.abs(W[1]) < 1e-12:
    # Vertical decision boundary: W1 * x1 + b = 0 => x1 = -b / W1
    x_boundary = -b / W[0]
    plt.axvline(x=x_boundary, color='green', linestyle='--', label='Decision boundary')
else:
    x2_vals = -(W[0] / W[1]) * x1_vals - b / W[1]
    plt.plot(x1_vals, x2_vals, color='green', linestyle='--', label='Decision boundary')

plt.title("Logistic Regression: Training Data and Decision Boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()

# ============================================
# (Optional) Plot loss vs. epoch to visualize convergence
# ============================================
plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.title("Training Loss vs. Epoch")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.grid(True)
plt.show()

