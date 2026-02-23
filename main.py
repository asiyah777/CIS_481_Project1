import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# -------------------------------------------------
# Load Data
# -------------------------------------------------
train_data = np.loadtxt("train.dat")
test_data = np.loadtxt("test.dat")

X_train = train_data[:, 0].reshape(-1, 1)
y_train = train_data[:, 1].reshape(-1, 1)

X_test = test_data[:, 0].reshape(-1, 1)
y_test = test_data[:, 1].reshape(-1, 1)

# -------------------------------------------------
# 12-Fold Cross Validation
# -------------------------------------------------
n = len(X_train)
fold_size = 5
num_folds = 12

avg_train_rmse = []
avg_test_rmse = []

for d in range(21):

    train_rmse_folds = []
    test_rmse_folds = []

    for fold in range(num_folds):

        start = fold * fold_size
        end = start + fold_size

        X_val = X_train[start:end]
        y_val = y_train[start:end]

        X_tr = np.concatenate((X_train[:start], X_train[end:]), axis=0)
        y_tr = np.concatenate((y_train[:start], y_train[end:]), axis=0)

        # ---- Scale X ----
        x_scaler = StandardScaler()
        X_tr_scaled = x_scaler.fit_transform(X_tr)
        X_val_scaled = x_scaler.transform(X_val)

        # ---- Polynomial transform ----
        poly = PolynomialFeatures(degree=d, include_bias=True)
        Phi_tr = poly.fit_transform(X_tr_scaled)
        Phi_val = poly.transform(X_val_scaled)

        # ---- Scale polynomial features ----
        phi_scaler = StandardScaler()
        Phi_tr_scaled = phi_scaler.fit_transform(Phi_tr)
        Phi_val_scaled = phi_scaler.transform(Phi_val)

        # ---- Scale y ----
        y_scaler = StandardScaler()
        y_tr_scaled = y_scaler.fit_transform(y_tr)

        # ---- Train model ----
        model = LinearRegression(fit_intercept=False)
        model.fit(Phi_tr_scaled, y_tr_scaled)

        # ---- Predict ----
        y_tr_pred_scaled = model.predict(Phi_tr_scaled)
        y_val_pred_scaled = model.predict(Phi_val_scaled)

        # Back to original scale
        y_tr_pred = y_scaler.inverse_transform(y_tr_pred_scaled)
        y_val_pred = y_scaler.inverse_transform(y_val_pred_scaled)

        # ---- RMSE in original space ----
        train_rmse = np.sqrt(mean_squared_error(y_tr, y_tr_pred))
        test_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))

        train_rmse_folds.append(train_rmse)
        test_rmse_folds.append(test_rmse)

    avg_train_rmse.append(np.mean(train_rmse_folds))
    avg_test_rmse.append(np.mean(test_rmse_folds))

    print(f"Degree {d}: "
          f"CV Train RMSE = {avg_train_rmse[-1]:.4f}, "
          f"CV Test RMSE = {avg_test_rmse[-1]:.4f}")

# -------------------------------------------------
# Select Best Degree
# -------------------------------------------------
best_degree = np.argmin(avg_test_rmse)
print("\nOptimal degree from CV:", best_degree)

# -------------------------------------------------
# Train Final Model on ALL Training Data
# -------------------------------------------------

# Scale X
x_scaler = StandardScaler()
X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled = x_scaler.transform(X_test)

# Polynomial transform
poly = PolynomialFeatures(degree=best_degree, include_bias=True)
Phi_train = poly.fit_transform(X_train_scaled)
Phi_test = poly.transform(X_test_scaled)

# Scale polynomial features
phi_scaler = StandardScaler()
Phi_train_scaled = phi_scaler.fit_transform(Phi_train)
Phi_test_scaled = phi_scaler.transform(Phi_test)

# Scale y
y_scaler = StandardScaler()
y_train_scaled = y_scaler.fit_transform(y_train)

# Train model
model = LinearRegression(fit_intercept=False)
model.fit(Phi_train_scaled, y_train_scaled)

# Predictions
y_train_pred_scaled = model.predict(Phi_train_scaled)
y_test_pred_scaled = model.predict(Phi_test_scaled)

y_train_pred = y_scaler.inverse_transform(y_train_pred_scaled)
y_test_pred = y_scaler.inverse_transform(y_test_pred_scaled)

# Compute final RMSE
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

print("\nFinal Model Results")
print("-------------------")
print("Best Degree:", best_degree)
print("Training RMSE:", train_rmse)
print("Test RMSE:", test_rmse)

print("\nLearned Weights (scaled feature space):")
print(model.coef_.flatten())

# -------------------------------------------------
# Plot Required Graph
# -------------------------------------------------
x_plot = np.linspace(1938.0, 2024.0, 400).reshape(-1, 1)

x_plot_scaled = x_scaler.transform(x_plot)
Phi_plot = poly.transform(x_plot_scaled)
Phi_plot_scaled = phi_scaler.transform(Phi_plot)

y_plot_scaled = model.predict(Phi_plot_scaled)
y_plot = y_scaler.inverse_transform(y_plot_scaled)

plt.figure(figsize=(8, 6))
plt.scatter(X_train, y_train, color='blue', label='Training Data')
plt.plot(x_plot, y_plot, color='red', linewidth=2, label='Polynomial Fit')

plt.xlim([1938.0, 2024.0])
plt.ylim([0.0, 140.0])

plt.xlabel("Year")
plt.ylabel("Federal Debt (% GDP)")
plt.title("Polynomial Curve Fitting of Federal Debt")
plt.legend()
plt.show()
